"""Localize a calibrated Blender piece silhouette from ordinary RGB differences."""
from functools import lru_cache

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from manipulation.alignment_sim import mesh_vertices
from manipulation.held_piece_alignment import camera_projection, fov
from manipulation.rank4_vision import RESTING_MESH_ORIGIN_Z_M


@lru_cache
def shape_slices(kind):
    mesh = mesh_vertices(kind) * 1000
    _, selected = np.unique(np.rint(mesh / .7), axis=0, return_index=True)
    mesh = mesh[selected]
    # Adjacent height bands preserve the narrow waist and broad base.
    groups = [mesh[(mesh[:,2]>=z-1.2)&(mesh[:,2]<=z+1.2)]
              for z in np.arange(0,mesh[:,2].max()+1,1.3)]
    groups = [g for g in groups if len(g)>=3]
    return np.concatenate(groups), np.cumsum([len(g) for g in groups[:-1]])


def raster(points, split, height, width):
    scale = 2
    mask = np.zeros((height*scale,width*scale),np.uint8)
    points = (points*scale + .5).astype(np.int32)
    for band in np.split(points,split):
        cv2.fillConvexPoly(mask,cv2.convexHull(band),255)
    return cv2.resize(mask, (width,height), interpolation=cv2.INTER_AREA) / 255.


def fit_piece(kind, target_m, images, camera_poses, references, arm_masks, *, held=False, output=None):
    target = 1000*np.asarray(target_m)
    vertices,split = shape_slices(kind)
    height = 8. if held else RESTING_MESH_ORIGIN_Z_M*1000
    margin = 12. if held else 8.
    observations = {}
    light = np.array([-110.,60.,320.])
    for view,image in images.items():
        project = camera_projection(np.asarray(camera_poses[view]),image.shape[:2],fov(view))
        # The expected square and piece asset define a crop. Neither supplies the observed pose.
        z_max = vertices[:,2].max()+height+(12 if held else 2)
        xyz = (np.array([[x,y,z] for x in (-margin-11,margin+11)
                         for y in (-margin-11,margin+11) for z in (0,z_max)])+np.r_[target,0])/1000
        uv = project(xyz)
        if not np.isfinite(uv).all():
            continue
        lo = np.maximum(0,np.floor(uv.min(axis=0)).astype(int)-4)
        hi = np.minimum(image.shape[:2][::-1],np.ceil(uv.max(axis=0)).astype(int)+4)
        if np.any(hi-lo<9):
            continue
        i,j = lo
        h,w = (hi-lo)[::-1]
        crop = np.s_[j:j+h,i:i+w]
        valid = cv2.dilate(arm_masks[view][crop].astype('uint8'),np.ones((5,5),np.uint8)) == 0
        rgb = image[crop]
        reference = references[view][crop]
        diff = np.max(cv2.absdiff(rgb,reference),axis=2).astype(float)
        visible = np.clip((diff-21.)/35.,0,1)*valid
        if np.sum(visible)<18:
            continue
        dark = rgb.mean(axis=2) < reference.mean(axis=2)
        target_mask=raster(project((vertices+np.r_[target,height])/1000)-lo,split,h,w)
        visible_area=float((target_mask*valid).sum())
        visible_fraction=visible_area/max(1.,target_mask.sum())
        observations[view] = (project,lo,visible,valid,rgb,dark,visible_area,visible_fraction)
    if not observations:
        raise ValueError('Calibrated RGB views have too little visible piece foreground')

    def unpack(p):
        if not held:
            return vertices + np.r_[p[:2],height]
        return Rotation.from_euler('xy',p[3:],degrees=True).apply(vertices) + p[:3]

    def images_at(p):
        xyz = unpack(p)
        # Shadow changes can be larger than the visible piece in an oblique
        # camera. Suppress dark residuals in the modeled cast footprint.
        shadow = light + (xyz-light)*((light[2]/(light[2]-xyz[:,2]))[:,None])
        for view,(project,lo,seen,valid,rgb,dark,area,fraction) in observations.items():
            pred=raster(project(xyz/1000)-lo,split,*seen.shape)
            shade=raster(project(shadow/1000)-lo,split,*seen.shape)
            shade=cv2.GaussianBlur(shade,(7,7),2.)
            evidence=seen*(1.-.95*shade*dark*(1.-pred))
            yield view,pred*valid,evidence,rgb,max(1.,area*fraction)

    def objective(p):
        view_error,weights = [],[]
        for _,pred,seen,_,weight in images_at(p):
            # Blending the contour affords subpixel fitting in the fixed image.
            present=cv2.GaussianBlur(pred,(3,3),.6)
            observed=cv2.GaussianBlur(seen,(3,3),.6)
            overlap=2*np.sum(np.minimum(present,observed))
            view_error.append(1.-overlap/max(1.,present.sum()+observed.sum()))
            weights.append(weight)
        return float(np.average(view_error,weights=weights)) + (.00001*float(np.dot(p[3:],p[3:])) if held else 0.)

    lo,hi = target-margin,target+margin
    limits=list(zip(lo,hi,strict=True))
    if held:
        limits += [(.3,16.),(-16.,16.),(-16.,16.)]
    starts=[]
    for dx,dy in [(0.,0.),(-4.,0.),(4.,0.),(0.,-4.),(0.,4.)]:
        xy=target+[dx,dy]
        starts.append(np.r_[xy,height,0.,0.] if held else xy)
    start=min(starts,key=objective)
    if held:
        starts=[start,*[np.r_[start[:2],z,rx,ry] for z in (5.,10.) for rx,ry in
                        ((0.,-10.),(0.,10.),(-10.,0.),(10.,0.))]]
    else:
        starts=[start]
    candidates=sorted(starts,key=objective)[:3 if held else 1]
    result=min((minimize(objective,initial,bounds=limits,method='Powell',
                         options=dict(xtol=.035,ftol=.0008,maxfev=320))
                for initial in candidates),key=lambda result:result.fun)
    values=result.x
    if result.fun>(.50 if held else .45) or np.any(np.abs(values[:2]-target)>margin-.35):
        raise ValueError(f'Calibrated RGB silhouette fit rejected ({result.fun:.3f})')
    if output is not None:
        for view,pred,seen,rgb,_ in images_at(values):
            out=rgb.copy()
            for mask,color in [(seen,(0,220,255)),(pred,(255,230,35))]:
                edges,_=cv2.findContours((mask>.45).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out,edges,-1,color,1)
            cv2.imwrite(str(output)+f'-{view}.png',out[...,::-1])
    return dict(xyz_mm=(values[:3].tolist() if held else [*values[:2],height]),
                lean_deg=(values[3:].tolist() if held else [0.,0.]), loss=float(result.fun),
                views={view:dict(foreground_px=float(seen.sum()),unoccluded_fraction=fraction,
                                 weight=max(1.,area*fraction))
                       for view,(_project,_lo,seen,_valid,_rgb,_dark,area,fraction) in observations.items()})
