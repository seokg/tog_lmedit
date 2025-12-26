import PIL
import PIL.Image
import dlib

try:
    import face_alignment
except Exception as e:
    print(f"[error] face_alignment not installed: {e}")
import numpy as np
import scipy
import scipy.ndimage
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

import mediapy as mp
import os
import glob
import cv2


def get_landmark(pil_frame, predictor, detector=None, fa=None):
    """get landmark with dlib
    :return: np.array shape=(68, 2)
    """
    if fa is not None:
        if isinstance(pil_frame, PIL.Image.Image):
            image = np.array(pil_frame)
        lms, _, bboxes = fa.get_landmarks(image, return_bboxes=True)
        if len(lms) == 0:
            return None
        return lms[0]

    if detector is None:
        detector = dlib.get_frontal_face_detector()
    if isinstance(pil_frame, PIL.Image.Image):
        img = np.array(pil_frame)
    dets = detector(img)

    for k, d in enumerate(dets):
        shape = predictor(img, d)
        break
    else:
        return None
    t = list(shape.parts())
    a = []
    for tt in t:
        a.append([tt.x, tt.y])
    lm = np.array(a)
    return lm


def align_face(
    filepath_or_image,
    predictor,
    output_size,
    detector=None,
    enable_padding=True,
    scale=1.0,
):
    """
    :param filepath: str
    :return: PIL Image
    """

    c, x, y = compute_transform(
        filepath_or_image, predictor, detector=detector, scale=scale
    )
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    img = crop_image(
        filepath_or_image, output_size, quad, enable_padding=enable_padding
    )

    # Return aligned image.
    return img


def crop_image(pil_frame, output_size, quad, enable_padding=True):
    x = (quad[3] - quad[1]) / 2
    qsize = np.hypot(*x) * 2
    # read image
    img = pil_frame

    transform_size = output_size
    # Shrink.
    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize = (
            int(np.rint(float(img.size[0]) / shrink)),
            int(np.rint(float(img.size[1]) / shrink)),
        )
        img = img.resize(rsize, PIL.Image.ANTIALIAS)
        quad /= shrink
        qsize /= shrink
    # Crop.
    border = max(int(np.rint(qsize * 0.1)), 3)
    crop = (
        int(np.floor(min(quad[:, 0]))),
        int(np.floor(min(quad[:, 1]))),
        int(np.ceil(max(quad[:, 0]))),
        int(np.ceil(max(quad[:, 1]))),
    )
    crop = (
        max(crop[0] - border, 0),
        max(crop[1] - border, 0),
        min(crop[2] + border, img.size[0]),
        min(crop[3] + border, img.size[1]),
    )
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        quad -= crop[0:2]
    # Pad.
    pad = (
        int(np.floor(min(quad[:, 0]))),
        int(np.floor(min(quad[:, 1]))),
        int(np.ceil(max(quad[:, 0]))),
        int(np.ceil(max(quad[:, 1]))),
    )
    pad = (
        max(-pad[0] + border, 0),
        max(-pad[1] + border, 0),
        max(pad[2] - img.size[0] + border, 0),
        max(pad[3] - img.size[1] + border, 0),
    )
    if enable_padding and max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
        img = np.pad(
            np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), "reflect"
        )
        h, w, _ = img.shape
        y, x, _ = np.ogrid[:h, :w, :1]
        mask = np.maximum(
            1.0 - np.minimum(np.float32(x) / pad[0], np.float32(w - 1 - x) / pad[2]),
            1.0 - np.minimum(np.float32(y) / pad[1], np.float32(h - 1 - y) / pad[3]),
        )
        blur = qsize * 0.02
        img += (scipy.ndimage.gaussian_filter(img, [blur, blur, 0]) - img) * np.clip(
            mask * 3.0 + 1.0, 0.0, 1.0
        )
        img += (np.median(img, axis=(0, 1)) - img) * np.clip(mask, 0.0, 1.0)
        img = PIL.Image.fromarray(np.uint8(np.clip(np.rint(img), 0, 255)), "RGB")
        quad += pad[:2]
    # Transform.
    try:
        img = img.transform(
            (transform_size, transform_size),
            PIL.Image.Transform.QUAD,
            (quad + 0.5).flatten(),
            PIL.Image.Resampling.BILINEAR,
        )
    except Exception as e:
        print(f"Error transforming image: {e}")
        img = img.transform(
            (transform_size, transform_size),
            PIL.Image.QUAD,
            (quad + 0.5).flatten(),
            PIL.Image.BILINEAR,
        )

    if output_size < transform_size:
        img = img.resize((output_size, output_size), PIL.Image.ANTIALIAS)
    return img


def compute_transform(pil_frame, predictor, detector=None, scale=1.0, fa=None):
    lm = get_landmark(pil_frame, predictor, detector, fa)
    if lm is None:
        raise Exception("Did not detect any faces in image")
    # lm_chin = lm[0: 17]  # left-right
    # lm_eyebrow_left = lm[17: 22]  # left-right
    # lm_eyebrow_right = lm[22: 27]  # left-right
    # lm_nose = lm[27: 31]  # top-down
    # lm_nostrils = lm[31: 36]  # top-down
    lm_eye_left = lm[36:42]  # left-clockwise
    lm_eye_right = lm[42:48]  # left-clockwise
    lm_mouth_outer = lm[48:60]  # left-clockwise
    # lm_mouth_inner = lm[60: 68]  # left-clockwise
    # Calculate auxiliary vectors.
    eye_left = np.mean(lm_eye_left, axis=0)
    eye_right = np.mean(lm_eye_right, axis=0)
    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_left = lm_mouth_outer[0]
    mouth_right = lm_mouth_outer[6]
    mouth_avg = (mouth_left + mouth_right) * 0.5
    eye_to_mouth = mouth_avg - eye_avg
    # Choose oriented crop rectangle.
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)

    x *= scale
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    return c, x, y


def crop_faces(
    IMAGE_SIZE,
    pil_frames,
    scale=1.0,
    center_sigma=1.0,
    xy_sigma=3.0,
    use_fa=False,
    dlib_path="./pretrained_models/shape_predictor_68_face_landmarks.dat",
):
    if use_fa:
        fa = face_alignment.FaceAlignment(
            face_alignment.LandmarksType._2D, flip_input=True
        )
        predictor = None
        detector = None
    else:
        fa = None
        predictor = dlib.shape_predictor(dlib_path)
        detector = dlib.get_frontal_face_detector()

    cs, xs, ys = [], [], []
    for pil_frame in tqdm(pil_frames):
        c, x, y = compute_transform(
            pil_frame, predictor, detector=detector, scale=scale, fa=fa
        )
        cs.append(c)
        xs.append(x)
        ys.append(y)

    cs = np.stack(cs)
    xs = np.stack(xs)
    ys = np.stack(ys)
    if center_sigma != 0:
        cs = gaussian_filter1d(cs, sigma=center_sigma, axis=0)

    if xy_sigma != 0:
        xs = gaussian_filter1d(xs, sigma=xy_sigma, axis=0)
        ys = gaussian_filter1d(ys, sigma=xy_sigma, axis=0)

    quads = np.stack([cs - xs - ys, cs - xs + ys, cs + xs + ys, cs + xs - ys], axis=1)
    quads = list(quads)

    crops, orig_images = crop_faces_by_quads(IMAGE_SIZE, pil_frames, quads)

    return crops, orig_images, quads


def crop_faces_by_quads(IMAGE_SIZE, pil_frames, quads):
    orig_images = []
    crops = []
    for quad, pil_frame in tqdm(zip(quads, pil_frames), total=len(quads)):
        crop = crop_image(pil_frame, IMAGE_SIZE, quad.copy())
        orig_images.append(pil_frame)
        crops.append(crop)
    return crops, orig_images


def calc_alignment_coefficients(pa, pb):
    matrix = []
    for p1, p2 in zip(pa, pb):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0] * p1[0], -p2[0] * p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1] * p1[0], -p2[1] * p1[1]])

    a = np.matrix(matrix, dtype=float)
    b = np.array(pb).reshape(8)

    res = np.dot(np.linalg.inv(a.T * a) * a.T, b)
    return np.array(res).reshape(8)


def paste_image_mask(inverse_transform, image, dst_image, mask, radius=0, sigma=0.0):
    image_masked = image.copy().convert("RGBA")
    pasted_image = dst_image.copy().convert("RGBA")
    if radius != 0:
        mask_np = np.array(mask)
        kernel_size = (radius * 2 + 1, radius * 2 + 1)
        kernel = np.ones(kernel_size)
        eroded = cv2.erode(
            mask_np, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        blurred_mask = cv2.GaussianBlur(eroded, kernel_size, sigmaX=sigma)
        blurred_mask = Image.fromarray(blurred_mask)
        image_masked.putalpha(blurred_mask)
    else:
        image_masked.putalpha(mask)

    projected = image_masked.transform(
        dst_image.size, Image.PERSPECTIVE, inverse_transform, Image.BILINEAR
    )
    pasted_image.alpha_composite(projected)
    return pasted_image


def paste_image(coeffs, img, orig_image):
    pasted_image = orig_image.copy().convert("RGBA")
    projected = img.convert("RGBA").transform(
        orig_image.size, Image.PERSPECTIVE, coeffs, Image.BILINEAR
    )
    pasted_image.paste(projected, (0, 0), mask=projected)
    return pasted_image


def main(video_dir, save_dir):
    image_size = 512
    scale = 1
    # if video_dir is folder
    if os.path.isdir(video_dir):
        files = sorted(glob.glob(os.path.join(video_dir, "*.mp4")))
    else:
        files = [video_dir]

    os.makedirs(save_dir, exist_ok=True)
    for index, fn in enumerate(files):
        print(f"[{index:03d}] {fn} is processing...")
        basename = os.path.basename(fn)
        save_fn = f"{save_dir}/{basename}"
        print(f"[{index:03d}] saving to " + save_fn + " ...")

        # if file exists, skip
        if os.path.exists(save_fn):
            print("skip")
            continue

        # read video
        # try:
        np_video = mp.read_video(fn)
        # except:
        # continue
        fps = np_video.metadata.fps
        pil_frames = [Image.fromarray(frame.astype(np.uint8)) for frame in np_video]

        # crop frames
        try:
            crops, orig_images, quads = crop_faces(
                image_size, pil_frames, scale, use_fa=False
                )
        except Exception as e:
            print(f"Error cropping frames: {e}")
            continue
        # save video
        np_crops = [np.array(crop) for crop in crops]
        np_crops = np.stack(np_crops)
        mp.write_video(save_fn, np_crops, fps=fps)

        # get inverse transform
        # inverse_transforms = [
        #     calc_alignment_coefficients(quad + 0.5, [[0, 0], [0, image_size], [image_size, image_size], [image_size, 0]])
        #     for quad in quads]

        # for i, (coeffs, crop, orig_image) in tqdm(
        #         enumerate(zip(inverse_transforms, crops, orig_images)), total=len(crops)):
        #     w = w[None]
        #     pasted_image = paste_image(coeffs, crop, orig_image)


# main
if __name__ == "__main__":
    import fire

    # os run command
    if False:
        cmd = "pip install dlib scikit-image face_alignment fire"
        os.system(cmd)

    fire.Fire(main)
