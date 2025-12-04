import cv2

def overlay_image(bg, overlay, x, y):
    if overlay is None:
        return bg

    h, w = overlay.shape[:2]

    if y + h > bg.shape[0] or x + w > bg.shape[1]:
        return bg

    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0
        for c in range(3):
            bg[y:y+h, x:x+w, c] = (
                alpha * overlay[:, :, c] +
                (1 - alpha) * bg[y:y+h, x:x+w, c]
            )
    else:
        bg[y:y+h, x:x+w] = overlay

    return bg
