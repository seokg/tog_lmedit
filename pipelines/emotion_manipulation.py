import os
import mediapy as mp
import torch
from PIL import Image

import numpy as np
from tqdm import tqdm

import sys

sys.path.append(".")
from data_preprocess.video_alignment import (
    crop_faces,
    calc_alignment_coefficients,
    paste_image,
)
from utils.mask import calc_masks, paste_image_mask
from utils.stylegan import render_stylegan, load_old_G
from utils.util import tensor2pil
from core.lms_loss import LMSLoss
from core.pti import VPTI

from models.seg_model_2 import BiSeNet
from einops import rearrange

DEBUG = False


# TODO
def main(
    save_dir="output_reenact_spv",
    save_ckpt_G="ckpt_video_G_tune",
    video_dir="./video/video.mp4",
    device="cuda:0",
    edit_scale=2,
    edit_type="all",
    ckpt_path="./pretrained_models/latent2lmsv2.pth",
    is_pti=False,
    is_mask_bg=False,
    max_frames=300,
    radius=20,
    inner_mask_dilation=0,
    save_frames=False,
):
    print(f"pipeline data: {video_dir}")
    # load video
    video_dir = f"{video_dir}"
    image_size = 1024
    scale_align = 1
    basename = os.path.basename(video_dir).split(".")[0]
    save_dir
    # set save dir
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(save_ckpt_G, exist_ok=True)
    # set save dir
    save_dir = os.path.join(save_dir, basename)

    # if os.path.exists(save_dir):
    #     exit()

    os.makedirs(save_dir, exist_ok=True)

    # load stylegan
    stylegan = load_old_G(None)
    G_synthesis = stylegan.synthesis.to(device)
    G_synthesis.eval()

    # read video
    print("reading video ...")
    try:
        tmp = mp.read_video(video_dir)[:max_frames]
    except Exception as e:
        print(f"Error reading video {video_dir}: {e}")  
        raise e

    # temporal sampling
    fps = tmp.metadata.fps
    if fps > 30:
        max_frames = max_frames * 2
    np_video = tmp[:max_frames]

    # save options as json
    import json

    options = {
        "video_dir": video_dir,
        "edit_scale": edit_scale,
        "edit_type": edit_type,
        "ckpt_path": ckpt_path,
        "is_pti": is_pti,
        "is_mask_bg": is_mask_bg,
        "max_frames": max_frames,
        "fps": fps,
        "radius": radius,
        "inner_mask_dilation": inner_mask_dilation,
    }
    with open(f"{save_dir}/opt.json", "w") as f:
        json.dump(options, f, indent=4)

    pil_frames = [Image.fromarray(frame.astype(np.uint8)) for frame in np_video]

    # save video
    np_oris = [np.array(x) for x in pil_frames]
    np_oris = np.stack(np_oris)
    if not os.path.exists(f"{save_dir}/ori.mp4"):
        for index, x in enumerate(np_oris):
            os.makedirs(f"{save_dir}/ori", exist_ok=True)
            mp.write_image(f"{save_dir}/ori/{index:03d}.jpg", x)
        t, h, w, c = np_oris.shape
        if h > 640:
            scale = 640 / h
            new_h = int(h * scale)
            new_w = int(w * scale)
            np_oris_ = mp.resize_video(np_oris, (new_h, new_w))
        else:
            np_oris_ = np_oris
        # np_oris_ = np_oris
        mp.write_video(os.path.join(f"{save_dir}", "ori.mp4"), np_oris_, fps=fps)
    else:
        print("skip saving ori.mp4")

    # crop frames
    if not os.path.exists(f"{save_dir}/crop.mp4"):
        print("cropping faces ...")
        try:
            crops, orig_images, quads = crop_faces(
                image_size, pil_frames, scale_align, use_fa=False
            )
        except Exception as e:
            print(f"Error cropping faces in {basename}: {e}")
            raise e

        # save video
        np_crops = [np.array(crop) for crop in crops]
        for index, np_crop in enumerate(np_crops):
            os.makedirs(f"{save_dir}/crop", exist_ok=True)
            mp.write_image(f"{save_dir}/crop/{index:03d}.jpg", np_crop)
        np_crops = np.stack(np_crops)
        np_crops_ = np_crops
        # t, h, w, c = np_crops.shape
        # if h > 640:
        #     scale = 640 / h
        #     new_h = int(h * scale)
        #     new_w = int(w * scale)
        #     np_crops_ = mp.resize_video(np_crops, (new_h, new_w))
        # else:
        mp.write_video(os.path.join(f"{save_dir}", "crop.mp4"), np_crops_, fps=fps)

        # save quads
        np_quads = np.stack(quads)
        np.save(f"{save_dir}/quads.npy", np_quads)
    else:
        # load
        np_crops = mp.read_video(f"{save_dir}/crop.mp4")[:max_frames]
        # to pil
        crops = [Image.fromarray(x.astype(np.uint8)) for x in np_crops]

        np_quads = np.load(f"{save_dir}/quads.npy")
        quads = [x for x in np_quads]
        quads = quads[:max_frames]
        print("skip saving crop.mp4")
    # get inverse transform
    inverse_transforms = [
        calc_alignment_coefficients(
            quad + 0.5,
            [[0, 0], [0, image_size], [image_size, image_size], [image_size, 0]],
        )
        for quad in quads
    ]

    # paste
    if DEBUG:
        if not os.path.exists(f"{save_dir}/sanity.mp4"):
            comp_video = []
            for i, (coeffs, crop, orig_image) in tqdm(
                enumerate(zip(inverse_transforms, crops, pil_frames)), total=len(crops)
            ):
                pasted_image = paste_image(coeffs, crop, orig_image)
                comp_video.append(np.array(pasted_image))
            comp_video = np.stack(comp_video)

            # save
            for index, x in enumerate(comp_video):
                os.makedirs(f"{save_dir}/sanity", exist_ok=True)
                mp.write_image(f"{save_dir}/sanity/{index:03d}.jpg", x)

            t, h, w, c = comp_video.shape
            if h > 640:
                scale = 640 / h
                new_h = int(h * scale)
                new_w = int(w * scale)
                comp_video_ = mp.resize_video(comp_video[..., :3], (new_h, new_w))
            else:
                comp_video_ = comp_video[..., :3]
            mp.write_video(
                os.path.join(f"{save_dir}", "sanity.mp4"), comp_video_, fps=fps
            )
        else:
            # load video
            comp_video = mp.read_video(f"{save_dir}/sanity.mp4")[:max_frames]
            print("skip saving sanity.mp4")

    ### get mask

    segmentation_model = BiSeNet(19).eval().requires_grad_(False)
    # segmentation_model.load_state_dict(torch.load(paths_config.segmentation_model_path))
    # segmentation_model = BiSeNet(n_classes=19)
    segmentation_model.load_weights()
    segmentation_model.to(device)
    outer_mask_dilation = 0  # 50
    border_pixels = outer_mask_dilation
    whole_image_border = True

    # set crops to tensor
    tensor_crops = [
        torch.from_numpy(x.transpose(2, 0, 1)).float() / 127.5 - 1 for x in np_crops
    ]  # [-1, 1] -> [-1, 1]

    content_masks, border_masks, full_masks = [], [], []
    if not os.path.exists(f"{save_dir}/full_mask.mp4"):
        print("calculating masks ...")
        for crop_tensor in tqdm(tensor_crops):
            crop_tensor = crop_tensor.unsqueeze(0).to(device)
            content_mask, border_mask, full_mask = calc_masks(
                crop_tensor,  # original image
                segmentation_model,  # segmentation model
                border_pixels,  # border pixels
                inner_mask_dilation,
                outer_mask_dilation,
                whole_image_border,
                is_bg=is_mask_bg,
            )
            content_masks.append(content_mask)
            border_masks.append(border_mask)
            full_masks.append(full_mask)
        # save
        pil_full_masks = [tensor2pil(x) for x in full_masks]
        for index, pil_full_mask in enumerate(pil_full_masks):
            os.makedirs(f"{save_dir}/full_mask", exist_ok=True)
            mp.write_image(f"{save_dir}/full_mask/{index:03d}.jpg", pil_full_mask)
        np_full_masks = [np.array(x) for x in pil_full_masks]
        np_full_masks = np.stack(np_full_masks)
        # expand  dimension and repeat
        np_full_masks = np.expand_dims(np_full_masks, axis=3)
        np_full_masks = np.repeat(np_full_masks, 3, axis=3)
        mp.write_video(
            os.path.join(f"{save_dir}", "full_mask.mp4"),
            np_full_masks[..., :3],
            fps=fps,
        )
    else:
        # load video
        np_full_masks = mp.read_video(f"{save_dir}/full_mask.mp4")[:, :, :, 0:1]
        np_full_masks = np_full_masks[:max_frames]
        full_masks = [
            torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float() / 127.5 - 1
            for x in np_full_masks
        ]
        # List[Tensor[B, C, H, W]]: range [-1, 1]
        print("skip saving full_mask.mp4")
    # full_masks = torch.stack(full_masks)
    ### do editing -------------------------------------------------------------

    ### inversion
    # save ws
    from modules_3rd.e4e.model_utils import e4e

    model = e4e().to(device)
    print("loading e4e done ...")
    import torchvision.transforms as transforms

    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    if not os.path.exists(f"{save_dir}/ws.pt"):
        ws = []
        print("inverting ...")
        for index, crop in tqdm(enumerate(crops)):
            torch_crop = transform(crop)
            y, code = model.inference(torch_crop.unsqueeze(0).to(device))
            codes = code.cpu()
            # torch.save(codes, f'{save_dir}/{index:03d}.pt')
            ws.append(codes)

        ws = torch.stack(ws, dim=1)  # [bs, ts, 18, 512]
        torch.save(ws, f"{save_dir}/ws.pt")  # [bs, ts, 18, 512]
    else:
        # load
        ws = torch.load(f"{save_dir}/ws.pt")  # [bs, ts, 18, 512]
        ws = ws[:, :max_frames]
        print("skip saving ws.pt")
    bs = ws.size(0)

    # generate video
    print("generating video ...")
    inverted_video = []
    for index, w in tqdm(enumerate(ws[0]), total=ws[0].size(0)):
        with torch.no_grad():
            tensor_image = render_stylegan(G_synthesis, w[None].to(device))
            pil_image = tensor2pil(tensor_image.cpu())
            inverted_video.append(pil_image)
    inverted_video = np.stack(inverted_video)
    mp.write_video(os.path.join(f"{save_dir}", "inverted.mp4"), inverted_video, fps=fps)
    print("generating video done ...")

    ### VPTI
    if is_pti:
        # import pdb; pdb.set_trace()
        print("load VPTI model ...")
        if not os.path.exists(f"{save_ckpt_G}/{basename}.pt"):
            vpti = VPTI(sg_type=2, device=device)
            vpti.set_steps(2_000)
            vpti.set_thresh(0.006)

            import time

            st = time.perf_counter()
            G_tune = vpti(crops, ws[0], stylegan, full_masks)
            print(f"[!!!!] PTI done in {time.perf_counter() - st} s")
            G_tune_synthesis = G_tune.synthesis
            torch.save(G_tune_synthesis, f"{save_ckpt_G}/{basename}.pt")
        else:
            G_tune_synthesis = torch.load(f"{save_ckpt_G}/{basename}.pt")
        G_tune_synthesis = G_tune_synthesis.to(device)
    else:
        print("no PTI")
        import copy

        G_tune_synthesis = copy.deepcopy(G_synthesis).to(device)

    ### do editing
    print("load editing directions ...")
    criterion_lms = LMSLoss().to(device)
    latent2pose = criterion_lms.model

    ### editing directions ---------------------
    ws_edits = {}
    ws_edits_ = torch.load("./pretrained_models/edits.pth")
    for k, v in ws_edits_.items():
        if k in ["angry", "contempt", "disgust", "sad", "surprise", "happy", "fear"]:
            print(k, v.shape)
            ws_edits[f"{k}"] = v.cpu().float()

    if edit_type == "all":
        edit_types = list(ws_edits.keys())
        edit_types.sort()
        print(
            edit_types
        )  # ['angry', 'contempt', 'disgust', 'fear', 'happy', 'sad', 'surprise']
    else:
        edit_types = [edit_type]

    print("loading modifier  model ...")
    from models.spv_model import Latent2LatentsLMS6 as Latent2Latents

    print(f"\t{ckpt_path}")
    num_mlp = 12
    model = Latent2Latents(num_mlp=num_mlp)
    state_dict = torch.load(ckpt_path)
    model.load_state_dict(state_dict)
    model = model.to(device)

    # editing
    # for edit_type in ["happy"]:
    for edit_type in edit_types:
        print(f"editing {edit_type} ... and saving to {save_dir}")
        import time

        st = time.perf_counter()
        with torch.no_grad():
            # editing
            w_delta = ws_edits[f"{edit_type}"].float().unsqueeze(1) * edit_scale
            ws_edit = ws.to(device) + w_delta.to(device)  # [bs, t, 18, 512]
            bs = ws_edit.size(0)

            # save
            torch.save(
                ws_edit[0], f"{save_dir}/ws_edit_{edit_type}_{edit_scale}.pt"
            )  # [bs, ts, 18, 512]
            ws_edit = ws_edit.to(device)

            # set input
            tmp_source = rearrange(ws, "b t n c -> (b t) n c")
            lm_src, _ = latent2pose(tmp_source.to(device))  # [bs*t/2, 68, 2]
            lm_src = rearrange(lm_src, "(b t) n c -> b t n c", b=bs)  # [bs/2, t, 68, 2]

            tmp_edit = rearrange(ws_edit, "b t n c -> (b t) n c")
            lm_edit, _ = latent2pose(tmp_edit.to(device))  # [bs*t/2, 68, 2]
            lm_edit = rearrange(
                lm_edit, "(b t) n c -> b t n c", b=bs
            )  # [bs/2, t, 68, 2]

            # set target
            lm_tgt = model.set_lms2(lm_edit, lm_src)
            input_label = model.str2label(edit_type)
            input_scale = torch.ones(bs, 1, 1, 1) * edit_scale

            ### forward corss-domain
            # no GT
            ws_out = model(
                ws_edit.to(device),
                lm_tgt.to(device),
                lm_edit.to(device),
                emotion_code=input_label.to(device),
                scale=input_scale.to(device),
            )  # [bs, t, 18, 512]
        print(f"[!!!!] editing {edit_type} done in {time.perf_counter() - st} s")

        ### to refine edit
        # save ws
        torch.save(
            ws_out[0], f"{save_dir}/ws_out_{edit_type}_{edit_scale}.pt"
        )  # [bs, ts, 18, 512]

        ###  generate
        # TODO
        print(f"generating {edit_type} ...")
        tensor_image_outs, tensor_image_edits = [], []
        for w_edit, w_out in tqdm(
            zip(ws_edit[0].cpu(), ws_out[0].cpu()), desc="stylegan inference"
        ):
            with torch.no_grad():
                # import pdb; pdb.set_trace()
                w_edit = w_edit.unsqueeze(0)
                w_out = w_out.unsqueeze(0)
                # render optimized edit
                tensor_image_out = render_stylegan(
                    G_tune_synthesis,
                    w_out.to(device),
                )
                # render original edit
                tensor_image_edit = render_stylegan(G_tune_synthesis, w_edit.to(device))
            tensor_image_outs.append(tensor_image_out.cpu())
            tensor_image_edits.append(tensor_image_edit.cpu())

        # -----------------------------------------------------------------------
        print(f"saving {edit_type} ...")
        edit_projections, optimized_projections = [], []
        for index in tqdm(range(len(tensor_image_outs)), desc="post-processing"):
            pil_edited_image = tensor2pil(tensor_image_edits[index])
            pil_optimized_image = tensor2pil(tensor_image_outs[index])
            full_mask_image = tensor2pil(full_masks[index].mul(2).sub(1)).convert("L")

            edit_projection = paste_image_mask(
                inverse_transforms[index],
                pil_edited_image,
                pil_frames[index],
                full_mask_image,
                radius=radius,
            )
            optimized_projection = paste_image_mask(
                inverse_transforms[index],
                pil_optimized_image,
                pil_frames[index],
                full_mask_image,
                radius=radius,
            )

            edit_projections.append(edit_projection)
            optimized_projections.append(optimized_projection)

        # save baseline
        if save_frames:
            for index, (x, x_crop) in tqdm(
                enumerate(zip(edit_projections, tensor_image_edits)),
                desc="saving baseline",
            ):
                x_crop = tensor2pil(x_crop).convert("RGB").resize((224, 224))
                os.makedirs(f"{save_dir}/baseline/", exist_ok=True)
                os.makedirs(
                    f"{save_dir}/baseline/{edit_type}_{edit_scale}", exist_ok=True
                )
                mp.write_image(
                    f"{save_dir}/baseline/{edit_type}_{edit_scale}/{index:03d}.jpg", x
                )

                os.makedirs(f"{save_dir}/baseline_crop", exist_ok=True)
                os.makedirs(
                    f"{save_dir}/baseline_crop/{edit_type}_{edit_scale}", exist_ok=True
                )
                mp.write_image(
                    f"{save_dir}/baseline_crop/{edit_type}_{edit_scale}/{index:03d}.jpg",
                    x_crop,
                )

        edit_projections = np.stack(edit_projections)
        t, h, w, c = edit_projections.shape
        if h > 640:
            scale = 640 / h
            new_h = int(h * scale)
            new_w = int(w * scale)
            edit_projections = mp.resize_video(edit_projections, (new_h, new_w))

        mp.write_video(
            os.path.join(f"{save_dir}", f"baseline_{edit_type}_{edit_scale}.mp4"),
            edit_projections[..., :3],
            fps=fps,
        )

        # save final
        if save_frames:
            for index, (x, x_crop) in tqdm(
                enumerate(zip(optimized_projections, tensor_image_outs)),
                desc="saving results",
            ):
                x_crop = tensor2pil(x_crop).convert("RGB").resize((224, 224))
                os.makedirs(f"{save_dir}/final/", exist_ok=True)
                os.makedirs(f"{save_dir}/final/{edit_type}_{edit_scale}", exist_ok=True)
                mp.write_image(
                    f"{save_dir}/final/{edit_type}_{edit_scale}/{index:03d}.jpg", x
                )

                os.makedirs(f"{save_dir}/final_crop/", exist_ok=True)
                os.makedirs(
                    f"{save_dir}/final_crop/{edit_type}_{edit_scale}", exist_ok=True
                )
                mp.write_image(
                    f"{save_dir}/final_crop/{edit_type}_{edit_scale}/{index:03d}.jpg",
                    x_crop,
                )

        optimized_projections = np.stack(optimized_projections)

        t, h, w, c = optimized_projections.shape
        if h > 640:
            scale = 640 / h
            new_h = int(h * scale)
            new_w = int(w * scale)
            optimized_projections = mp.resize_video(
                optimized_projections, (new_h, new_w)
            )
        mp.write_video(
            os.path.join(f"{save_dir}", f"final_{edit_type}_{edit_scale}.mp4"),
            optimized_projections[..., :3],
            fps=fps,
        )


# main
if __name__ == "__main__":
    import fire

    fire.Fire(main)  # main()
