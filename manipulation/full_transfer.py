"""Run a simulated chess-piece transfer with calibrated cameras and optional XY ACT."""
import argparse
from contextlib import nullcontext
from copy import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from manipulation.alignment_sim import ASSETS, SETUP, TAPE, Scene, bounded, calibration, fixed_patch, mesh_vertices, paired_rgb, save
from manipulation.rank4_transfer import DT, Renderer, TrialStop, World, location, pb, read, videos
from robot_calibration.records import ARM

START = (location('a1', .092) + location('h8', .092)) / 2
TRAVEL_PITCH = np.deg2rad(60)
TRANSIT_Z = .056
CARRY_Z = .043
OPEN_ANGLE = .19
GRASP_HEIGHT = {'knight': .010, 'pawn': .008, 'rook': .0133, 'bishop': .011,
                'queen': .014, 'king': .014}
GRASP_OFFSET_MM = {'pawn': (-2.,0.), 'rook': (-4.,0.), 'bishop': (-2.,0.),
                   'queen': (-6.,0.), 'king': (-8.,0.)}
CLOSE_TARGET_TICKS = 2062
WRIST_FLEX = ARM.index('wrist_flex')


def archived_wrist_limits(geo, seed):
    ticks = geo.ticks(seed)
    record = geo.cal['wrist_flex']
    return tuple(sorted(float(geo.command(ticks | {'wrist_flex': record[key]})[WRIST_FLEX])
                        for key in ('range_min', 'range_max')))


def wrist_urdf(source, output, limits):
    root = ET.parse(source)
    bound = root.find("./joint[@name='wrist_flex']/limit")
    if bound is None:
        raise ValueError(f'Missing wrist_flex limit in {source}')
    for key, value in zip(('lower', 'upper'), limits, strict=True):
        bound.set(key, repr(value))
    for mesh in root.findall('.//mesh'):
        mesh.set('filename', str((source.parent / mesh.attrib['filename']).resolve(strict=True)))
    root.write(output, encoding='utf-8', xml_declaration=True)
    return output


LOST_DURING_CARRY = 'Lost the lifted piece during carry'


class TransferWorld(World):
    def snapshot(self):
        return super().snapshot() | dict(piece_kind=self.kind, piece_color=self.color, resolution_percentage=50)


class Transfer:
    point = Scene.point
    ik = Scene.ik

    def __init__(self, args, trace, decisions):
        self.args, self.trace, self.decisions = args, trace, decisions
        registered, seed = calibration()
        self.geo = copy(registered)
        self.geo.board_from_base = registered.board_from_base.copy()
        self.geo.board_from_base[1,3] -= getattr(args, 'board_away_mm', 0.)/1000
        self.geo.board_from_base[2,3] += args.base_shim_mm/1000
        bench = getattr(args, 'bench', None)
        if bench is not None:
            self.geo.board_from_base = np.asarray(bench['board_from_base'])
        self.geo.base_from_board = np.linalg.inv(self.geo.board_from_base)
        limits = archived_wrist_limits(self.geo, seed) if getattr(args, 'archived_wrist', False) else None
        if limits is not None:
            self.geo.robot = copy(self.geo.robot)
            self.geo.robot.lo = self.geo.robot.lo.copy()
            self.geo.robot.hi = self.geo.robot.hi.copy()
            self.geo.robot.lo[WRIST_FLEX], self.geo.robot.hi[WRIST_FLEX] = limits
        self.pick_pitch = seed[1:4].sum()
        self.pitch = TRAVEL_PITCH
        seed = seed.copy()
        seed[5] = OPEN_ANGLE
        self.goal = self.geo.command(bench['start_ticks']) if bench is not None else self.ik(seed, START)
        self.source, self.destination = args.pair.split('-')
        self.kind = args.piece
        self.color = getattr(args,'color','white')
        contact_path = getattr(args,'contact_profiles',None)
        profile = read(contact_path)['profiles'].get(self.kind,{}) if contact_path else {}
        default_height = profile.get('height_mm',1000*GRASP_HEIGHT[self.kind])/1000
        self.height = default_height if args.grasp_height_mm is None else args.grasp_height_mm/1000
        requested_ticks = getattr(args,'close_target_ticks',None)
        self.close_target_ticks = profile.get('close_target_ticks',CLOSE_TARGET_TICKS) if requested_ticks is None else requested_ticks
        if (not 0 < self.height < .030 or not np.isfinite(profile.get('stiffness_n_m',1000))
                or profile.get('stiffness_n_m',1000)<=0 or
                not self.geo.cal['gripper']['range_min']<=self.close_target_ticks<self.geo.ticks(seed)['gripper']):
            raise ValueError('Invalid simulator grip height, tape stiffness or closing target')
        self.six_piece_act = getattr(args,'act_schema','legacy')=='six-piece'
        self.vertical_approach = getattr(args,'vertical_approach',False)
        self.grasp_wrist_delta_deg = getattr(args,'grasp_wrist_delta_deg',0.)
        self.grasp_offset = (args.grasp_offset_mm if args.grasp_offset_mm is not None
                             else profile.get('grasp_offset_mm',GRASP_OFFSET_MM.get(self.kind,(0.,0.))))
        if np.shape(self.grasp_offset)!=(2,) or not np.isfinite(self.grasp_offset).all():
            raise ValueError('Invalid simulator grasp offset')
        tape_urdf = Path(profile.get('tape_urdf',TAPE))
        knight_urdf = Path(profile.get('knight_contact_urdf',TAPE.with_name('knight-contact.urdf'))) if self.kind=='knight' else None
        spawn = location(self.source, .0011) + np.r_[np.asarray(args.offset_mm) / 1000, 0.]
        self.pickup_reference = getattr(args,'pickup_reference_offset_mm',None)
        self.camera_pickup = getattr(args,'camera_pickup',False)
        self.pickup_camera_bias_mm = np.asarray(getattr(args,'pickup_camera_bias_mm',(0.,0.)),dtype=float)
        self.grasp_reference_radius_mm = getattr(args,'grasp_reference_radius_mm',None)
        self.carry_step_s = getattr(args,'carry_step_s',.055)
        self.smooth_carry = getattr(args,'smooth_carry',False)
        self.camera_place = getattr(args,'camera_place',False)
        self.smooth_camera_placement = getattr(args,'smooth_camera_placement',False)
        self.smooth_placement_alignment = getattr(args,'smooth_placement_alignment',False)
        self.placement_act_limit_mm = getattr(args,'placement_act_limit_mm',None)
        self.placement_vision_limit_mm = getattr(args,'placement_vision_limit_mm',None)
        self.placement_descent_step_s = getattr(args,'placement_descent_step_s',None)
        self.archive_opening = getattr(args,'archive_opening_cadence',False)
        self.release_lower_mm = getattr(args,'release_lower_mm',0.)
        release_model = getattr(args,'release_model',None)
        self.release_model = read(release_model) if release_model else None
        if self.release_model is not None:
            shift = np.asarray(self.release_model['command_mm'],dtype=float)
            if (self.release_model['piece']!=self.kind or self.release_model['square']!=self.destination
                    or shift.shape!=(2,) or not np.isfinite(shift).all() or np.linalg.norm(shift)>5):
                raise ValueError('Release correction does not match the piece and destination')
        with TemporaryDirectory(prefix='chess-wrist-') if limits is not None else nullcontext() as temporary:
            simulation_urdf = wrist_urdf(tape_urdf, Path(temporary)/'robot.urdf', limits) if temporary else tape_urdf
            self.world = TransferWorld(self.geo, self.goal, spawn, np.deg2rad(args.yaw_deg), .6, .6, .05,
                                       mass_g=2 if self.kind == 'knight' else 3,
                                       asset_dir=ASSETS, collision_parts=('board', 'piece'), tape_urdf=simulation_urdf,
                                       tape_stiffness=profile.get('stiffness_n_m',1000), tape_damping=1., piece_kind=self.kind,
                                       contact_knight_urdf=knight_urdf)
        if limits is not None:
            world = self.world
            bullet = pb.getJointInfo(world.robot, world.joints[WRIST_FLEX], physicsClientId=world.client)[8:10]
            if not np.allclose(bullet, limits, rtol=0., atol=1e-8):
                pb.disconnect(world.client)
                raise RuntimeError('Bullet wrist-flex limits differ from the calibrated IK limits')
            world.materials['wrist_flex_limits_deg'] = np.rad2deg(limits).tolist()
        if profile:
            disabled = profile.get('disabled_plastic',[])
            for name,side in zip(('fixed','moving'),self.world.jaw_links,strict=True):
                if name in disabled:
                    pb.setCollisionFilterPair(self.world.robot,self.world.piece,side[0],-1,0,
                                              physicsClientId=self.world.client)
            self.world.materials['tape_contact']['disabled_plastic']=disabled
            if 'hull_inset_m' in profile:
                self.world.materials['tape_contact']['hull_inset_m']=profile['hull_inset_m']
        self.world.kind = self.kind
        self.world.color = self.color
        self.phase = 'initialize'
        self.report = dict(pair=args.pair, piece=self.kind, piece_color=self.color,
                           source_offset_mm=args.offset_mm, yaw_deg=args.yaw_deg,
                           registration=SETUP, sim_base_shim_mm=args.base_shim_mm,
                           planned_start_mm=(1000*START).tolist(),
                           pickup_tip_height_mm=1000*self.height, commanded_close_ticks=self.close_target_ticks,
                           grasp_offset_local_mm=self.grasp_offset,
                           grasp_wrist_delta_deg=self.grasp_wrist_delta_deg,
                           vertical_approach=self.vertical_approach,
                           pickup_reference_offset_mm=self.pickup_reference,
                           camera_pickup=self.camera_pickup, camera_place=self.camera_place,
                           grasp_reference_radius_mm=self.grasp_reference_radius_mm,
                           carry_step_s=self.carry_step_s, smooth_carry=self.smooth_carry,
                           smooth_camera_placement=self.smooth_camera_placement,
                           smooth_placement_alignment=self.smooth_placement_alignment,
                           placement_act_limit_mm=self.placement_act_limit_mm,
                           placement_vision_limit_mm=self.placement_vision_limit_mm,
                           placement_descent_step_s=self.placement_descent_step_s,
                           requested_act_steps=args.steps if args.checkpoint else 0,
                           act_deadband_mm=args.deadband_mm,
                           executed_act_steps={'pickup': 0, 'placement': 0},
                           materials=self.world.materials, phases={})
        self.policy = self.renderer = None
        if contact_path:
            self.report['contact_profiles'] = str(contact_path)
        if limits is not None:
            self.report['wrist_flex_limits_deg'] = np.rad2deg(limits).tolist()
        if release_model:
            self.report['release_model'] = str(release_model)
        self.carry = []

    def open(self):
        if self.args.checkpoint:
            import torch

            torch.set_num_threads(2)
            torch.manual_seed(531)
            with self.args.checkpoint.open('rb') as stream:
                digest = hashlib.file_digest(stream,'sha256').hexdigest()
            if self.args.sha256 and digest != self.args.sha256:
                raise ValueError('Frozen checkpoint hash differs from training artifact')
            self.report['checkpoint'] = dict(path=str(self.args.checkpoint), sha256=digest)
            self.report['act_schema'] = self.args.act_schema
            self.policy = torch.jit.load(str(self.args.checkpoint),map_location='cpu').eval()
        if not self.args.no_render:
            self.renderer = Renderer(self.args.output)

    def capture(self, label):
        if self.renderer is not None:
            return self.renderer.pair(self.world, label)

    def stamp(self, name):
        now = self.world.measure()
        self.report['phases'][name] = now
        self.capture(name)
        return now

    def physics(self, target, seconds, *, ramp=False):
        start = self.goal
        self.goal = np.asarray(target).copy()
        if not ramp:
            self.world.command(self.goal)
        count = max(1,round(seconds/DT))
        for i in range(count):
            command = start+(self.goal-start)*(i+1)/count if ramp and i+1<count else self.goal
            if ramp:
                self.world.command(command)
            self.world.step()
            if (i % 8 and i != count-1):
                continue
            now = self.world.measure()
            self.trace.write(json.dumps(now | {'phase':self.phase,'target':command.tolist()})+'\n')
            if now['arm_board_force_n'] > .01:
                raise TrialStop(f"Arm contacted the board ({now['arm_board_force_n']:.3f} N)")
            if self.phase in ('carry', 'lift-clear'):
                self.carry.append(now)
                if now['board_gap_m'] < .001 or max(now['jaw_force_n']) < .003:
                    raise TrialStop(LOST_DURING_CARRY)

    def move(self, target, pitch=None, *, wrist_roll=None):
        start = self.point(self.goal)
        first_pitch = self.goal[1:4].sum()
        final_pitch = first_pitch if pitch is None else pitch
        first_roll = self.goal[4]
        roll_change = 0. if wrist_roll is None else wrist_roll-first_roll
        steps = max(1,int(np.ceil(max(np.linalg.norm(target-start)/.003,
                     abs(final_pitch-first_pitch)/np.deg2rad(2),abs(roll_change)/np.deg2rad(2)))))
        carrying = self.phase=='carry'
        duration = self.carry_step_s if carrying else .055
        ramp = ((carrying and self.smooth_carry)
                or (self.phase=='placement-alignment' and self.smooth_placement_alignment)
                or (self.phase=='camera-placement' and self.smooth_camera_placement))
        if self.phase=='placement-descent' and self.placement_descent_step_s is not None:
            duration = self.placement_descent_step_s
            ramp = True
        for fraction in np.linspace(0.,1.,steps+1)[1:]:
            self.pitch = first_pitch + (final_pitch-first_pitch)*fraction
            seed = self.goal
            if wrist_roll is not None:
                seed = seed.copy()
                seed[4] = first_roll + roll_change*fraction
            self.physics(self.ik(seed,start+(target-start)*fraction),duration,ramp=ramp)
        self.physics(self.goal,.10)
        if np.linalg.norm(self.point(self.world.joints_now())-target) > .001:
            raise TrialStop('Position control missed the requested waypoint by over 1 mm')

    def align(self, square, phase):
        if self.policy is None:
            self.stamp(self.phase)
            return
        import torch

        patch = fixed_patch(self.geo,square,.004)
        center = location(square)[:2]
        for i in range(self.args.steps):
            frame = self.renderer.index
            rgb = paired_rgb(*self.capture(f'{self.phase}-{i+1}'),patch)
            # Round-trip the simulated feedback through the archived tick mapping.
            ticks = self.geo.ticks(self.world.joints_now())
            tip = self.point(self.geo.command(ticks))
            if self.six_piece_act:
                from manipulation.shared_alignment import state as shared_state

                state = shared_state(tip,center,phase,self.kind)
            else:
                state = np.r_[tip[2]*100,np.zeros(5),(tip[:2]-center)*100,phase,self.kind=='pawn'].astype('f')
            before = self.world.measure()
            with torch.inference_mode():
                action = bounded(self.policy(torch.from_numpy(rgb)[None],torch.from_numpy(state)[None])[0].numpy())
            if not np.isfinite(action).all():
                raise TrialStop('Nonfinite ACT proposal')
            applied = action
            plan = {}
            if phase and self.placement_act_limit_mm is not None:
                applied = action * min(1.,self.placement_act_limit_mm/max(np.linalg.norm(action),1e-9))
                plan['applied_mm'] = applied.tolist()
            execute = np.linalg.norm(applied) > self.args.deadband_mm
            self.decisions.write(json.dumps(dict(phase=self.phase,step=i+1,frame=frame,ticks=ticks,
                                                 state=state.tolist(),proposal_mm=action.tolist(),execute=bool(execute),
                                                 before=before) | plan)+'\n')
            if not execute:
                break
            self.move(self.point(self.goal)+np.r_[applied/1000,0.])
            self.report['executed_act_steps'][('pickup','placement')[phase]] += 1
        self.stamp(self.phase)

    def jaw(self, angle):
        for target in np.linspace(self.goal[5],angle,17)[1:]:
            self.physics(np.r_[self.goal[:5],target],.06)
        self.physics(self.goal,.30)

    def release(self):
        if self.archive_opening:
            cadence=self.release_model['opening_cadence']
            state=self.geo.ticks(self.world.joints_now())
            start=state['gripper']
            opened=self.geo.ticks(np.r_[self.goal[:5],OPEN_ANGLE])['gripper']
            step=cadence['step_ticks']
            interval=cadence['interval_s']
            travel=cadence['active_travel_ticks']
            if not 1<=step<=15 or not 0.03<=interval<=.5 or not step<=travel<=150:
                raise ValueError('Invalid archived opening cadence')
            self.report['archive_opening'] = cadence | {'start_ticks':start}
            for tick in range(start+step,min(opened,start+travel)+1,step):
                angle=self.geo.command(state | {'gripper':tick})[5]
                self.physics(np.r_[self.goal[:5],angle],interval)
        self.jaw(OPEN_ANGLE)

    def grip_offset(self, q):
        return (self.geo.fk(q)[:3,:3] @ np.r_[np.asarray(self.grasp_offset)/1000,0.])[:2]

    def camera_pair(self,label):
        frame = self.renderer.index
        images, poses = self.renderer.pair(self.world,label,raw_rgb=True)
        refs, occlusion = self.renderer.pair(self.world,label+'-reference',raw_rgb=True,empty_reference=True)
        return images,poses,refs,occlusion,frame

    def observe_piece(self, square, label, *, held=False, overview=None):
        from manipulation.transfer_vision import fit_piece

        images,poses,refs,occlusion,frame = self.camera_pair(label)
        if overview is not None:
            for live,early in zip((images,poses,refs,occlusion),overview[:4],strict=True):
                live['fixed']=early['fixed']
        estimate = fit_piece(self.kind,location(square)[:2],images,poses,refs,occlusion,held=held,
                             output=self.args.output/label)
        estimate.update(frame=frame, reference_frame=frame+1)
        if overview is not None:
            estimate['fixed_overview_frame']=overview[-1]
        self.report[label] = estimate
        return np.asarray(estimate['xyz_mm'])[:2]/1000

    def run(self):
        self.physics(self.goal,.5)
        start = self.stamp('start')
        if np.linalg.norm(np.asarray(start['tip'])-START) > .0003:
            raise TrialStop('Start tip differs from the requested 92 mm board center')
        overview=self.camera_pair('pickup-overview') if self.camera_pickup else None
        self.phase = 'approach'
        self.move(np.r_[START[:2],TRANSIT_Z],TRAVEL_PITCH)
        self.move(location(self.source,TRANSIT_Z),TRAVEL_PITCH)
        self.stamp('source-above')
        observation_z = max(.024, mesh_vertices(self.kind)[:,2].max()) if self.six_piece_act or self.kind not in ('knight','pawn') else .024
        observation=location(self.source,observation_z)
        if self.pickup_reference is not None:
            observation[:2]+=np.asarray(self.pickup_reference)/1000
        self.move(observation,self.pick_pitch)
        if self.camera_pickup:
            self.phase = 'camera-pickup'
            detected = self.observe_piece(self.source,'camera-pickup',overview=overview)
            if np.any(self.pickup_camera_bias_mm):
                detected = detected + self.pickup_camera_bias_mm/1000
                self.report['pickup_camera_bias_mm'] = self.pickup_camera_bias_mm.tolist()
            self.move(np.r_[detected,observation_z])
        self.phase = 'pickup-alignment'
        self.align(self.source,0)
        self.phase = 'pickup-descent'
        point = self.point(self.goal)
        aim = point[:2]
        if self.grasp_reference_radius_mm is not None:
            residual = aim-detected
            distance = np.linalg.norm(residual)
            radius = self.grasp_reference_radius_mm/1000
            aim = detected+residual*min(1.,radius/max(distance,1e-9))
            self.report['grasp_reference'] = dict(actor_aim_mm=(point[:2]*1000).tolist(),
                                                  camera_aim_mm=(detected*1000).tolist(),
                                                  applied_aim_mm=(aim*1000).tolist())
        clearance_z = max(point[2], mesh_vertices(self.kind)[:,2].max()+.005)
        if self.grasp_wrist_delta_deg:
            roll = self.goal[4] + np.deg2rad(self.grasp_wrist_delta_deg)
            margin = np.deg2rad(5)
            if not self.geo.robot.lo[4]+margin <= roll <= self.geo.robot.hi[4]-margin:
                raise TrialStop('Pickup wrist roll outside the calibrated joint envelope')
            self.move(np.r_[point[:2],clearance_z])
            self.move(np.r_[point[:2],clearance_z],wrist_roll=roll)
        grasp_xy = aim+self.grip_offset(self.goal)
        if self.vertical_approach:
            # Establish the lateral clearance with open jaws before entering the piece's height band.
            self.move(np.r_[grasp_xy,clearance_z])
        self.move(np.r_[grasp_xy,self.height])
        self.stamp('pre-close')
        self.phase = 'pickup-close'
        close_ticks = self.geo.ticks(self.goal) | {'gripper':self.close_target_ticks}
        self.jaw(self.geo.command(close_ticks)[5])
        self.stamp('closed')
        self.phase = 'lift'
        self.move(np.r_[self.point(self.goal)[:2],CARRY_Z])
        lifted = self.stamp('lifted')
        if lifted['board_gap_m'] < .002 or lifted['board_contacts'] or max(lifted['jaw_force_n']) < .003:
            raise TrialStop('Pickup did not lift a retained piece clear of the board')
        self.phase = 'carry'
        destination = location(self.destination,CARRY_Z)
        self.move((self.point(self.goal)+destination)/2)
        self.stamp('mid-carry')
        self.move(destination)
        self.stamp('destination-above')
        self.phase = 'placement-approach'
        hover = location(self.destination,self.height+.006)
        hover[:2] += self.grip_offset(self.goal)
        self.move(hover)
        self.phase = 'placement-alignment'
        self.align(self.destination,1)
        if self.camera_place:
            self.phase = 'camera-placement'
            detected = self.observe_piece(self.destination,'camera-placement',held=True)
            bias = np.asarray(self.release_model['command_mm'])/1000 if self.release_model else np.zeros(2)
            visual_step = destination[:2] - detected
            if self.placement_vision_limit_mm is not None:
                self.report['raw_placement_vision_step_mm'] = (visual_step*1000).tolist()
                distance_mm = np.linalg.norm(visual_step)*1000
                visual_step *= min(1.,self.placement_vision_limit_mm/max(distance_mm,1e-9))
            step = visual_step + bias
            self.report['release_correction'] = dict(visual_xy_step_mm=(1000*(step-bias)).tolist(),
                                                       archive_xy_bias_mm=(1000*bias).tolist(),
                                                       lower_mm=self.release_lower_mm)
            self.move(self.point(self.goal)+np.r_[step,0.])
        drop_point = self.point(self.goal)
        drop_xy = drop_point[:2]
        release_z = self.height+.002-self.release_lower_mm/1000
        self.phase = 'placement-descent'
        if abs(release_z-drop_point[2])>1e-6:
            self.move(np.r_[drop_xy,release_z])
        prerelease = self.stamp('pre-release')
        if max(prerelease['jaw_force_n']) < .003:
            raise TrialStop('Piece left the grasp before the release command')
        self.phase = 'release'
        self.release()
        self.stamp('open')
        self.phase = 'retreat'
        self.move(np.r_[drop_xy,CARRY_Z])
        self.phase = 'settle'
        self.physics(self.goal,1.)
        final = self.stamp('settled')
        error = float(np.linalg.norm(np.asarray(final['xyz'][:2])-destination[:2])*1000)
        self.report['landing_error_mm'] = error
        if error > 5 or final['tilt_deg'] >= 14 or not final['board_contacts'] or max(final['jaw_force_n']) >= .01 or final['linear_speed_m_s'] >= .002:
            raise TrialStop('Final piece missed the 5 mm upright, detached and settled criteria')
        self.report['outcome'] = 'passed'

    def finish(self):
        if self.carry:
            relative_positions, relative_rotations = [], []
            for sample in [self.report['phases']['lifted'], self.carry[-1]]:
                hand = self.geo.fk(sample['joints'])
                relative_positions.append(hand[:3,:3].T @ (np.asarray(sample['xyz'])-hand[:3,3]))
                relative_rotations.append(hand[:3,:3].T @ Rotation.from_quat(sample['orientation_xyzw']).as_matrix())
            self.report['carry'] = dict(samples=len(self.carry),
                min_board_gap_lower_bound_mm=1000*min(x['board_gap_m'] for x in self.carry),
                board_gap_query_limit_mm=1000*self.world.board_gap_limit,
                max_tilt_deg=max(x['tilt_deg'] for x in self.carry),
                min_pad_force_n=min(min(x['tape_force_n']) for x in self.carry),
                piece_motion_in_gripper_mm=1000*np.linalg.norm(relative_positions[1]-relative_positions[0]),
                piece_rotation_in_gripper_deg=float(np.rad2deg(Rotation.from_matrix(
                    relative_rotations[1] @ relative_rotations[0].T).magnitude())))
        self.report['final'] = self.world.measure()
        pb.disconnect(self.world.client)
        save(self.args.output/'summary.json',self.report)
        if self.renderer is not None:
            self.renderer.close()
            if self.renderer.index:
                videos(self.args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('piece',choices=tuple(GRASP_HEIGHT))
    parser.add_argument('pair')
    parser.add_argument('--color',choices=('white','black'),default='white')
    parser.add_argument('--yaw-deg',type=float,default=0.)
    parser.add_argument('--offset-mm',type=float,nargs=2,default=(0.,0.))
    parser.add_argument('--pickup-reference-offset-mm',type=float,nargs=2,
                        help='archived or externally estimated board XY for the pickup approach')
    parser.add_argument('--camera-pickup',action='store_true',help='localize pickup from fresh calibrated RGB views')
    parser.add_argument('--pickup-camera-bias-mm',type=float,nargs=2,default=(0.,0.),
                        help='local board-frame correction to the camera pickup reference')
    parser.add_argument('--grasp-reference-radius-mm',type=float,
                        help='limit the final pregrasp aim excursion from the camera estimate')
    parser.add_argument('--carry-step-s',type=float,default=.055,
                        help='seconds per interpolated carry waypoint')
    parser.add_argument('--smooth-carry',action='store_true',
                        help='interpolate carry motor targets across each physics segment')
    parser.add_argument('--camera-place',action='store_true',help='center the held piece from fresh calibrated RGB views')
    parser.add_argument('--smooth-camera-placement',action='store_true',
                        help='interpolate motor targets during held-piece camera centering')
    parser.add_argument('--smooth-placement-alignment',action='store_true',
                        help='interpolate placement ACT motor targets across each physics segment')
    parser.add_argument('--placement-vision-limit-mm',type=float,
                        help='limit the planar held-piece centering correction')
    parser.add_argument('--placement-act-limit-mm',type=float,
                        help='limit the planar ACT correction during placement alignment')
    parser.add_argument('--placement-descent-step-s',type=float,
                        help='interpolate closed-jaw descent targets over this time per waypoint')
    parser.add_argument('--release-model',type=Path,help='local release bias applied after camera centering')
    parser.add_argument('--archive-opening-cadence',action='store_true',help='replay the archived initial jaw-opening cadence')
    parser.add_argument('--release-lower-mm',type=float,default=0.,
                        help='lower the release waypoint by this amount, or raise it with a negative value')
    parser.add_argument('--grasp-offset-mm',type=float,nargs=2,
                        help='planned fixture-specific XY offset in the gripper frame')
    parser.add_argument('--grasp-height-mm',type=float,help='fixed-tip height at jaw closure')
    parser.add_argument('--grasp-wrist-delta-deg',type=float,default=0.,
                        help='wrist roll change above the piece before grasping')
    parser.add_argument('--base-shim-mm',type=float,default=1.5)
    parser.add_argument('--archived-wrist', action='store_true',
                        help='use wrist-flex limits from the archived encoder calibration')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--act-schema',choices=('legacy','six-piece'),default='legacy')
    parser.add_argument('--contact-profiles',type=Path,help='validated simulation contact profiles')
    parser.add_argument('--vertical-approach',action='store_true',help='set the open-jaw offset above the piece for descent')
    parser.add_argument('--close-target-ticks',type=int,help='simulator jaw target for contact probes')
    parser.add_argument('--sha256')
    parser.add_argument('--steps',type=int,default=3)
    parser.add_argument('--deadband-mm',type=float,default=.25)
    parser.add_argument('--no-render',action='store_true')
    args = parser.parse_args()
    cells = args.pair.split('-')
    if len(set(cells)) != 2 or len(cells)!=2 or any(len(x)!=2 or x[0] not in 'abcdefgh' or x[1] not in '12345678' for x in cells):
        parser.error('Specify two different board squares as source-destination')
    if args.steps < 1 or (args.checkpoint and args.no_render) or not np.isfinite([
            args.yaw_deg,args.base_shim_mm,*args.offset_mm,*(args.grasp_offset_mm or ()),
            *(args.pickup_reference_offset_mm or ())]).all():
        parser.error('Use finite starts and at least one decision, with rendering enabled for a checkpoint')
    if args.no_render and (args.camera_pickup or args.camera_place):
        parser.error('Camera alignment requires rendering')
    if args.camera_pickup and args.pickup_reference_offset_mm is not None:
        parser.error('Choose fresh camera pickup or a supplied reference')
    if not np.linalg.norm(args.pickup_camera_bias_mm)<=5 or (
            np.any(args.pickup_camera_bias_mm) and not args.camera_pickup):
        parser.error('Use camera pickup for a local correction of up to 5 mm')
    if args.grasp_reference_radius_mm is not None and (
            not args.camera_pickup or not 0<=args.grasp_reference_radius_mm<=8):
        parser.error('A grasp radius needs camera pickup and a finite radius in [0, 8] mm')
    if not .025<=args.carry_step_s<=.30:
        parser.error('Carry waypoint time must be between 0.025 and 0.30 seconds')
    if args.release_model and not args.camera_place:
        parser.error('Apply the release correction with camera placement')
    if args.placement_vision_limit_mm is not None and (
            not args.camera_place or not 0<=args.placement_vision_limit_mm<=12):
        parser.error('Use camera placement for a visual correction limit in [0, 12] mm')
    if args.placement_act_limit_mm is not None and (
            not args.camera_place or not 0<=args.placement_act_limit_mm<=2):
        parser.error('Use camera placement for an ACT correction limit in [0, 2] mm')
    if args.placement_descent_step_s is not None and not .055<=args.placement_descent_step_s<=.30:
        parser.error('Placement descent waypoint time must be in [0.055, 0.30] seconds')
    if args.archive_opening_cadence and not args.release_model:
        parser.error('An archived opening cadence needs a release model')
    if not -4<=args.release_lower_mm<=2 or (args.release_lower_mm and not args.release_model):
        parser.error('Use a release model for an opening waypoint adjustment in [-4, 2] mm')
    if args.checkpoint and args.act_schema=='legacy' and args.piece not in ('knight','pawn'):
        parser.error('The alignment checkpoint accepts only knight or pawn')
    if not 0 <= args.deadband_mm < 2:
        parser.error('ACT deadband must be in [0, 2) mm')
    if args.grasp_height_mm is not None and not 0 < args.grasp_height_mm < 30:
        parser.error('Grasp height must be in (0, 30) mm')
    if not -90<=args.grasp_wrist_delta_deg<=90:
        parser.error('Grasp wrist roll change must be in [-90, 90] degrees')
    args.output.mkdir(parents=True)
    with (args.output/'trace.jsonl').open('w') as trace, (args.output/'decisions.jsonl').open('w') as decisions:
        trial = Transfer(args,trace,decisions)
        try:
            trial.open()
            trial.run()
        except (TrialStop,ValueError) as exc:
            trial.report.update(outcome='failed',failure_phase=trial.phase,reason=str(exc))
            trial.capture('failure')
        finally:
            trial.finish()
        print(args.piece,args.pair,trial.report.get('outcome'),trial.report.get('failure_phase'),
              trial.report.get('landing_error_mm'),trial.report.get('reason'),flush=True)


if __name__ == '__main__':
    main()
