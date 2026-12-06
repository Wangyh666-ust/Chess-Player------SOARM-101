"""Local operator review of the saved wrist frame at the b5 low hover."""
import sys
import tkinter as tk
from tkinter import ttk


def review(path, destination='b5'):
    root = tk.Tk()
    root.title(f'{destination} — wrist check')
    root.attributes('-topmost', True)
    photo = tk.PhotoImage(file=path)
    if photo.width() > root.winfo_screenwidth() - 80 or photo.height() > root.winfo_screenheight() - 180:
        photo = photo.subsample(2)
    ttk.Label(root, image=photo).pack()
    ttk.Label(root, text=f'Is the held knight centered over {destination} at a low hover, with its nose pointing toward rank 8?').pack()
    accepted = False

    def confirm():
        nonlocal accepted
        accepted = True
        root.quit()

    ttk.Button(root, text='Centered and facing rank 8 — lower with ACT', command=confirm).pack(side='left')
    ttk.Button(root, text='Stop', command=root.quit).pack(side='right')
    root.protocol('WM_DELETE_WINDOW', root.quit)
    root.bind('<Escape>', lambda _: root.quit())
    root.bind('<KeyPress-s>', lambda _: root.quit())
    root.mainloop()
    root.destroy()
    return accepted


if __name__ == '__main__':
    sys.exit(0 if review(*sys.argv[1:]) else 1)
