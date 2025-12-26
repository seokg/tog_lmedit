import sys
import glob
import os
import torch
import torch.nn as nn
from torchvision import transforms

import cv2
from cv2 import circle

from PIL import Image
import numpy as np
import mediapy as mp
from torch.utils.data import Dataset


sys.path.append(".")
sys.path.append("..")
from models.layers import LinearLayer

# from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from utils.stylegan import *

from utils.util import toggle_grad

IMAGE_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
)

FULL_IMAGE_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
)


class Latent2Lm(nn.Module):
    # TODO
    def __init__(self):
        # w  (bs, 18, 512)
        self.VEC_SIZE: int = 18
        self.NUM_LANDMARKS = 68

        super().__init__()
        self.mlps = nn.ModuleList()
        for _ in range(self.VEC_SIZE):
            self.mlps.append(LinearLayer(512, 512, bias=True))

        # output of aggregation is 68 * 2 (landmarks * x and y)
        self.output = nn.ModuleList()
        self.output.append(LinearLayer(512, self.NUM_LANDMARKS, bias=False, act="none"))
        self.output.append(LinearLayer(512, self.NUM_LANDMARKS, bias=False, act="none"))
        self.output.append(LinearLayer(512, 6, bias=False, act="none"))

    def forward(self, w):
        """
        input:
            w:   (bs, self.VEC_SIZE, 512)
        output:
            lms: (bs, 68)
            lms: (bs, 6)
        """
        # print(f"Shape of w: {w.shape}")

        # processing each vectors
        latent_codes = []
        for i, mlp in enumerate(self.mlps):
            vec = mlp(w[:, i, :])
            latent_codes.append(vec)

        latent_codes: torch.Tensor = torch.stack(latent_codes)

        # Aggregate by summation
        # merging: either sum or cat
        latent_codes = torch.sum(latent_codes, dim=0)
        # l: (bs, 512)
        # aggregate 18 vectors for each landmark
        # lms = self.aggregation(l).view(-1, 68, 2) # the last layer outputs a vector of size 68 * 2 to account for x and y, so we reinterpret each landmark to have 2 values
        # print(f"Shape of lms: {lms.shape}")
        lm_x = self.output[0](latent_codes)
        lm_y = self.output[1](latent_codes)
        pose = self.output[2](latent_codes)
        lms = torch.stack((lm_x, lm_y), dim=2)
        return lms, pose


class Trainer:
    def __init__(
        self,
        opts,
        device,
        stylegan,
    ):
        self.opts = opts
        self.sg_type = opts.sg_type
        self.device = device

        self.mse_criterion = torch.nn.MSELoss(reduction="mean")
        self.max_epoch = 1_000
        self.bs = 4
        self.lr = 1e-4

        self.pool = torch.nn.AdaptiveAvgPool2d([200, 200])

        # init model
        self.model = Latent2Lm()
        self.G = stylegan

        # state = torch.load('ckpt_latent2lms/best/best.pth')
        # self.model.load_state_dict(state)

    def __call__(self):
        # fix G
        toggle_grad(self.G, False)
        self.model = self.model.to(self.device)

        # set optimzier
        optimizer = self.get_optimizer(self.model, self.lr)

        # set train loop
        dataset = LatentLMDataset3(
            self.opts.latent_dir, self.opts.mm_dir, self.opts.lms_dir, is_train=True
        )
        # dataset = LatentLMDataset2(self.opts.latent_dir, self.opts.param_dir, is_train=True)
        dataloader_params = {
            "batch_size": self.bs,
            "shuffle": True,
            "num_workers": 16,
            "drop_last": True,
        }
        dataloader = torch.utils.data.DataLoader(dataset, **dataloader_params)

        valid_dataset = LatentLMDataset3(
            self.opts.latent_dir, self.opts.mm_dir, self.opts.lms_dir, is_train=False
        )
        # valid_dataset = LatentLMDataset2(self.opts.latent_dir, self.opts.param_dir, is_train=False)
        self.valid_bs = 1
        dataloader_params = {
            "batch_size": self.valid_bs,
            "shuffle": False,
            "num_workers": 16,
            "drop_last": True,
        }
        valid_dataloader = torch.utils.data.DataLoader(
            valid_dataset, **dataloader_params
        )

        import datetime

        dt = datetime.datetime.now().strftime("%m-%d_%H-%M-%S")
        os.makedirs("./ckpt_latent2lms", exist_ok=True)
        os.makedirs(f"./ckpt_latent2lms/{dt}", exist_ok=True)
        os.makedirs(f"./ckpt_latent2lms/{dt}/log_images", exist_ok=True)
        tb_writer = SummaryWriter(log_dir=f"./ckpt_latent2lms/{dt}")
        global_step = 0
        best_loss = 1_000_000
        loss_lambda_dict = {
            "recon": self.opts.recon_lambda,
        }

        # save self.opts as json
        import json

        with open(f"./ckpt_latent2lms/{dt}/opts.json", "w") as f:
            json.dump(self.opts.__dict__, f, indent=4)

        # train loop
        for epoch in range(self.max_epoch):
            # train ------------------------------------------------------------
            for step, (ws, pose, lms) in enumerate(dataloader):
                global_step += 1
                # global_step = len(dataloader)*epoch+ step

                loss_dict = {
                    "exp": 0,
                    "pose": 0,
                    "id": 0,
                    "reg": 0,
                }
                # get data
                ws = ws.to(self.device)  # input
                lms = lms.to(self.device)  # target
                pose = pose.to(self.device)  # target

                # forward model
                pred_lms, pred_pose = self.model(ws)

                ### compute loss
                # exp
                loss_dict["recon"] = self.mse_criterion(lms, pred_lms)
                loss_dict["recon"] += self.mse_criterion(pose, pred_pose)

                # total
                loss = 0
                for key in loss_lambda_dict.keys():
                    loss += loss_dict[key]

                loss_dict["total"] = loss

                # update
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # log
                prefix = "train"
                if step % 10 == 0:
                    for key in loss_dict.keys():
                        tb_writer.add_scalar(
                            f"{prefix}/{key}", loss_dict[key], global_step
                        )

                if step % 10 == 0:
                    print("*" * 20)
                    print(f"[{epoch:04d}] step: {step:06d}")
                    for key in loss_dict.keys():
                        print(f"\t[{key}] {loss_dict[key]:0.5f}")

                # save
                # if global_step % 1_000 == 0:
                #     with torch.no_grad():
                #         torch_y = self.G.synthesis(pred_ws, noise_mode='const', force_fp32=True)
                #         torch_x = self.G.synthesis(ws, noise_mode='const', force_fp32=True)

                #     tmps   = [torch_x, torch_y]
                #     images = [self.pool(x).clip(-1, 1) for x in tmps]
                #     torchvision.utils.save_image(torch.cat(images, dim=0), \
                #         nrow=self.bs, normalize=True, value_range=(-1,1), \
                #         fp=f"./ckpt_latent2lms/{save_base}/log_images/{global_step:09d}.jpg")

                # if global_step % 5_000 == 0:
                #     torch.save(self.model.state_dict(), f"./ckpt_latent2lms/{save_base}/latest.pth")

                # validation ------------------------------------------------------------
                valid_running_loss_dict = {
                    "recon": 0,
                }
                valid_datalen = len(valid_dataloader)
                if global_step % 5_000 == 0:
                    combined_vis = np.empty(shape=(0, 1024 * 2, 3), dtype=np.uint8)

                    for step, (ws, pose, lms) in enumerate(valid_dataloader):
                        # get data
                        if step == 10:
                            print(f"[validation | {epoch:04d}]", step)

                        # get data
                        with torch.no_grad():
                            # get data
                            ws = ws.to(self.device)  # input
                            lms = lms.to(self.device)  # target
                            pose = pose.to(self.device)  # target

                            # forward model
                            pred_lms, pred_pose = self.model(ws)  # (bs, 68, 2)

                            # compute loss
                            valid_running_loss_dict["recon"] += self.mse_criterion(
                                lms, pred_lms
                            )
                            valid_running_loss_dict["recon"] += self.mse_criterion(
                                pose, pred_pose
                            )

                            if step > valid_datalen - 4:
                                # save last four comparison images
                                # import pdb; pdb.set_trace()
                                original_vis = LatentLMDataset3.vis_results(
                                    ws, lms, G.to(device)
                                )
                                prediction_vis = LatentLMDataset3.vis_results(
                                    ws, pred_lms, G.to(device)
                                )
                                comparison_vis = np.concatenate(
                                    (original_vis, prediction_vis), axis=1
                                )
                                combined_vis = np.concatenate(
                                    (combined_vis, comparison_vis), axis=0
                                )
                                print(combined_vis.shape)

                            if step == valid_datalen - 1:
                                Image.fromarray(combined_vis).save(
                                    f"./ckpt_latent2lms/{dt}/comparison_{global_step}.jpg"
                                )

                    # total
                    for key in valid_running_loss_dict.keys():
                        valid_running_loss_dict[key] /= valid_datalen

                    for key in valid_running_loss_dict.keys():
                        loss += valid_running_loss_dict[key] * loss_lambda_dict[key]
                    valid_running_loss_dict["total"] = loss

                    prefix = "valid"
                    for key in valid_running_loss_dict.keys():
                        tb_writer.add_scalar(
                            f"{prefix}/{key}", valid_running_loss_dict[key], epoch
                        )

                    tb_writer.flush()

                    print(
                        f"[{epoch:04d} ] validation loss: {valid_running_loss_dict['total']}"
                    )

                    if best_loss > valid_running_loss_dict["total"].item():
                        print(
                            f"[{epoch:04d} ] best loss: {valid_running_loss_dict['total']}"
                        )
                        best_loss = valid_running_loss_dict["total"].item()
                        torch.save(
                            self.model.state_dict(), f"./ckpt_latent2lms/{dt}/best.pth"
                        )

                # [end] validation ------------------------------------------------------------
            # [end] train ------------------------------------------------------------

    def set_steps(self, steps=1_000):
        self.steps = steps

    def set_thresh(self, thresh):
        self.thresh = thresh

    def get_optimizer(self, model, lr=1e-4):
        return torch.optim.Adam(model.parameters(), lr=lr)


class LatentDataset(Dataset):
    def __init__(
        self, latent_dir="data/FFHQ-e4e", param_dir="data/FFHQ-3dmm", is_train=True
    ):
        names_tmp = glob.glob1(latent_dir, "*.pt")
        # get names
        names = [os.path.basename(x).split(".")[0] for x in names_tmp]
        names.sort()

        tmp_ws = []
        tmp_params = []
        for name in names:
            # check if exist
            # print(name)
            fn_ws = os.path.join(latent_dir, f"{name}.pt")
            if not os.path.exists(fn_ws):
                continue

            fn_param = os.path.join(param_dir, f"{name}.npy")
            if not os.path.exists(fn_param):
                continue

            tmp_ws.append(fn_ws)
            tmp_params.append(fn_param)
        # print("total data: ", len(tmp_ws))
        # print("total data: ", len(tmp_params))
        assert len(tmp_params) == len(tmp_ws), "len(ws) != len(params)"
        data_len = len(tmp_ws)
        train_len = int(data_len * 0.97)

        if is_train:
            self.ws = tmp_ws[:train_len]
            self.params = tmp_params[:train_len]
        else:
            self.ws = tmp_ws[train_len:]
            self.params = tmp_params[train_len:]

        assert len(self.ws) == len(self.params), "len(ws) != len(params)"

        print(f"ws: {len(self.ws)}")
        print(f"3dmm: {len(self.params)}")
        print("done loading dataset")

    def __len__(self):
        return len(self.ws)

    def __getitem__(self, index):
        ws = torch.load(self.ws[index])[0]
        param = self.read_3dmm(self.params[index])
        coeff = self.gather_coeff(param)[0]

        return ws, coeff

    @staticmethod
    def read_3dmm(param_dir):
        return np.load(param_dir, allow_pickle=True).tolist()

    @staticmethod
    def gather_coeff(coeffs_dict):
        """
        Parameters:
            coeffs_dict     -- a dict of torch.tensors
        Return:
            torch_coeffs          -- torch.tensor, size (T, 256)
        """
        id_ = coeffs_dict["id"]  # (t, 80) [0:79]
        exp_ = coeffs_dict["exp"]  # (t, 64)[80:143]
        tex_ = coeffs_dict["tex"]  # (t, 80) [144:223]
        angle_ = coeffs_dict["angle"]  # (t, 3) [224:226]
        gamma_ = coeffs_dict["gamma"]  # (t, 27) [227:253]
        trans_ = coeffs_dict["trans"]  # (t, 3) [254:256]
        # check if data is tensor or np array
        if isinstance(id_, np.ndarray):
            np_coeffs = np.concatenate(
                [id_, exp_, tex_, angle_, gamma_, trans_], axis=1
            )
            torch_coeffs = torch.from_numpy(np_coeffs)
        elif isinstance(id_, torch.tensor):
            torch_coeffs = torch.cat([id_, exp_, tex_, angle_, gamma_, trans_], dim=1)
        return torch_coeffs


class LatentLMDataset(LatentDataset):
    def __getitem__(self, index):
        ws = torch.load(self.ws[index])[0]
        param = self.read_3dmm(self.params[index])
        coeff = self.gather_coeff(param)[0]
        # TODO
        # get lms
        lms = self.get_lms(param)[0]
        return ws, coeff, lms

    def get_lms(self, coeffs_dict):
        """
        Parameters:
            coeffs_dict     -- a dict of torch.tensors
        Return:
            torch_coeffs          -- torch.tensor, size (T, 256)
        """
        lms = coeffs_dict["lm68"]  # (1, 68, 2) / ndarray
        lms = self.process_lms(lms)
        lms = torch.from_numpy(lms)
        return lms

    @staticmethod
    def process_lms(lms, size=224):
        lms = lms / int(size)  # [0,1]
        lms = lms * 2 - 1
        return lms

    @staticmethod
    def vis_results(w, lms, G, file_name="test") -> None:
        """
        bs = 1

        input:
        w : (bs,18,512)
        lms: (bs, 68) - normalized coordinate [-1,1]
        G: StyleGAN generator

        output: np_vis (h,w,3)

        """
        with torch.no_grad():
            torch_img = G(w)  # (bs, 3, 1024, 1024)

        # convert torch image to np image
        np_img = LatentLMDataset.torch2np(torch_img[0])

        # mark the positon of lms
        np_vis = LatentLMDataset.mark(np_img, lms)

        return np_vis

    @staticmethod
    def torch2np(torch_img: torch.Tensor) -> np.ndarray:
        """
        Converts a Tensor generated by the StyleGAN2 generator into a numpy array.

        Parameters
        ----------
        torch_img : Tensor
            A Tensor representing the image
        """
        np_img = (
            torch_img.permute(1, 2, 0)
            .add_(1.0)
            .mul(127.5)
            .clamp_(0, 255)
            .to("cpu", torch.uint8)
            .numpy()
        )
        return np_img

    @staticmethod
    def mark(np_img: np.ndarray, lms: torch.Tensor) -> np.ndarray:
        """
        Marks an image with all of its landmarks.

        Parameters
        ----------
        np_img : ndarray
            A numpy array representing the image. The image is expected to be 1024 by 1024.
        lms: Tensor
            A normalized [-1, 1] coordinate to be transformed to the image's coordinates
        """
        marked_img = np_img.copy()

        for landmark in lms.squeeze(0):
            circle(
                marked_img,
                LatentLMDataset.transform_coordinate(landmark, 1024),
                5,
                (255, 0, 0),
                -1,
            )

        return marked_img

    @staticmethod
    def transform_coordinate(
        normalized_coordinate: torch.Tensor, img_size: int
    ) -> (int, int):
        x: float = normalized_coordinate[0].to("cpu").item()
        y: float = normalized_coordinate[1].to("cpu").item()

        def transform(coord: float) -> int:
            return int((coord + 1) * img_size / 2)

        return (transform(x), transform(y))


class LatentLMDataset2(LatentDataset):
    def __getitem__(self, index):
        ws = torch.load(self.ws[index])[0]
        lms = self.read_npy(self.params[index])  # already normalized to [-1,1]
        lms = torch.from_numpy(lms).float()
        return ws, None, lms

    @staticmethod
    def read_npy(param_dir):
        return np.load(param_dir)



class LatentLMDataset3(LatentDataset):
    def __init__(
        self,
        latent_dir="data/FFHQ-e4e",
        mm_dir="data/FFHQ-3dmm",
        lm_dir="data/FFHQ-lms",
        is_train=True,
    ):
        names_tmp = glob.glob1(latent_dir, "*.pt")
        # get names
        names = [os.path.basename(x).split(".")[0] for x in names_tmp]
        names.sort()

        tmp_ws = []
        tmp_mm = []
        tmp_lm = []
        for name in names:
            # check if exist
            # print(name)
            fn_ws = os.path.join(latent_dir, f"{name}.pt")
            if not os.path.exists(fn_ws):
                continue

            fn_mm = os.path.join(mm_dir, f"{name}.npy")
            if not os.path.exists(fn_mm):
                continue

            fn_lm = os.path.join(lm_dir, f"{name}.npy")
            if not os.path.exists(fn_lm):
                continue

            tmp_ws.append(fn_ws)
            tmp_mm.append(fn_mm)
            tmp_lm.append(fn_lm)
        # print("total data: ", len(tmp_ws))
        # print("total data: ", len(tmp_params))
        assert len(tmp_mm) == len(tmp_ws), "len(ws) != len(params)"
        assert len(tmp_mm) == len(tmp_lm), "len(ws) != len(lm)"
        data_len = len(tmp_ws)
        train_len = int(data_len * 0.97)

        if is_train:
            self.ws = tmp_ws[:train_len]
            self.mm = tmp_mm[:train_len]
            self.lm = tmp_lm[:train_len]
        else:
            self.ws = tmp_ws[train_len:]
            self.mm = tmp_mm[train_len:]
            self.lm = tmp_lm[train_len:]

        assert len(self.ws) == len(self.mm), "len(ws) != len(mm)"
        assert len(self.ws) == len(self.lm), "len(ws) != len(lm)"

        print(f"ws: {len(self.ws)}")
        print(f"3dmm: {len(self.mm)}")
        print(f"lm: {len(self.lm)}")
        print("done loading dataset")

    def __getitem__(self, index):
        ws = torch.load(self.ws[index])[0]
        lms = self.read_npy(self.lm[index])  # already normalized to [-1,1]
        lms = torch.from_numpy(lms).float()

        param = self.read_3dmm(self.mm[index])
        coeff = self.gather_pose(param)[0]

        return ws, coeff, lms

    @staticmethod
    def read_npy(param_dir):
        return np.load(param_dir)

    @staticmethod
    def vis_results(w, lms, G, color="red"):
        """
        bs = 1

        input:
        w : (bs,18,512)
        lms: (bs, 68) - normalized coordinate [-1,1]
        G: StyleGAN generator

        output: np_vis (h,w,3)

        """
        # TODO
        with torch.no_grad():
            # torch_img = G(w) # (bs, 3, 1024, 1024)
            torch_img = G(w, noise_mode="const", force_fp32=True)

        # convert torch image to np image
        np_img = LatentLMDataset3.torch2np(torch_img[0])

        # mark the positon of lms
        np_vis = LatentLMDataset3.mark(np_img, lms, color=color)

        return np_vis

    @staticmethod
    def gather_pose(coeffs_dict):
        """
        Parameters:
            coeffs_dict     -- a dict of torch.tensors
        Return:
            torch_coeffs          -- torch.tensor, size (T, 256)
        """
        angle_ = coeffs_dict["angle"]  # (t, 3) [224:226]
        trans_ = coeffs_dict["trans"]  # (t, 3) [254:256]
        # check if data is tensor or np array
        if isinstance(angle_, np.ndarray):
            np_coeffs = np.concatenate([angle_, trans_], axis=1)
            torch_coeffs = torch.from_numpy(np_coeffs)
        elif isinstance(angle_, torch.tensor):
            torch_coeffs = torch.cat([angle_, trans_], dim=1)
        return torch_coeffs




def draw_axis(image_size, theta_x, theta_y, theta_z):
    image = np.ones((image_size, image_size, 3), dtype=np.uint8) * 255

    # Define the origin of the axes (center of the image)
    origin = (image_size // 2, image_size // 2)

    # Define the length of the axes in pixels (adjust as needed)
    axis_length = image_size // 3

    # Rotation matrices for each axis
    rot_x = np.array(
        [
            [1, 0, 0],
            [0, np.cos(theta_x), -np.sin(theta_x)],
            [0, np.sin(theta_x), np.cos(theta_x)],
        ]
    )

    rot_y = np.array(
        [
            [np.cos(theta_y), 0, np.sin(theta_y)],
            [0, 1, 0],
            [-np.sin(theta_y), 0, np.cos(theta_y)],
        ]
    )

    np.array(
        [
            [np.cos(theta_z), -np.sin(theta_z), 0],
            [np.sin(theta_z), np.cos(theta_z), 0],
            [0, 0, 1],
        ]
    )

    # Define the axes vectors
    x_axis = np.dot(rot_y, np.dot(rot_x, np.array([1, 0, 0])))
    y_axis = np.dot(rot_y, np.dot(rot_x, np.array([0, 1, 0])))
    z_axis = np.dot(rot_y, np.dot(rot_x, np.array([0, 0, 1])))

    # Draw the X, Y, and Z axes
    cv2.line(
        image,
        origin,
        tuple((origin + axis_length * x_axis[:2]).astype(int)),
        (0, 0, 255),
        2,
    )  # Red for X-axis
    cv2.line(
        image,
        origin,
        tuple((origin - axis_length * y_axis[:2]).astype(int)),
        (0, 255, 0),
        2,
    )  # Green for Y-axis
    cv2.line(
        image,
        origin,
        tuple((origin + axis_length * z_axis[:2]).astype(int)),
        (255, 0, 0),
        2,
    )  # Blue for Z-axis

    return image


if __name__ == "__main__":
    import glob
    import os
    import torch

    import argparse

    # python core/latent2lms.py --param_dir /data/dataset/FFHQ/e4e/  --latent_dir /data/dataset/FFHQ/e4e/
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--latent_dir", default="/data/FFHQ-e4e/", type=str)
    parser.add_argument("--mm_dir", default="/data/FFHQ-3dmm/", type=str)
    parser.add_argument("--lms_dir", default="/data/FFHQ-lms/", type=str)
    parser.add_argument("--sg_type", default=2, type=int)

    parser.add_argument("--recon_lambda", default=1, type=float)
    opts = parser.parse_args()

    ###
    device = "cuda:0"
    mlp_num = 18
    G = load_old_G(None, "../pretrained_models/ffhq.pkl").synthesis.to(device)
    
    if True:
        model = Latent2Lm().to(device)
        state = torch.load("latent2lmsv2.pth")
        model.load_state_dict(state)
        model.eval()

        valid_dataset = LatentLMDataset3(
            opts.latent_dir, opts.mm_dir, opts.lms_dir, is_train=False
        )
        dataloader_params = {
            "batch_size": 1,
            "shuffle": False,
            #   'num_workers': 16,
            "drop_last": True,
        }
        valid_dataloader = torch.utils.data.DataLoader(
            valid_dataset, **dataloader_params
        )
        for step, (ws, pose, lms) in enumerate(valid_dataloader):
            # get data
            if step == 20:
                break
                print(f"[validation | {epoch:04d}]", step)

            # get data
            with torch.no_grad():
                # get data
                ws = ws.to(device)  # input
                lms = lms.to(device)  # target
                pose = pose.to(device)  # target

                lms_pred, pose = model(ws)

                np_vis = LatentLMDataset3.vis_results(ws, [lms, lms_pred], G)

                mp.write_image(f"{step:05d}.png", np_vis)

    else:
        model = Latent2Lm().to(device)
        state = torch.load("latent2lmsv2.pth")
        model.load_state_dict(state)
        model.eval()

        with torch.no_grad():
            # Generate an image
            # z = torch.randn(1,512, device=device)
            import glob

            latents = glob.glob(
                "/source/skg/spv_plusplus/output_reenact//curry_jsjw*.pt"
            )
            # latents  = glob.glob("/data/HDTF/ffhq_align/*/*-e4e-latents/*.pt")
            latents.sort()
            for i, latent_fn in enumerate(latents):
                print(latent_fn)
                index = os.path.basename(latent_fn).split(".")[0]
                video_name = os.path.basename(os.path.split(latent_fn)[0])
                # print(i, len(latents))
                latent = torch.load(latent_fn)

                video = []
                from tqdm import tqdm

                for ws in tqdm(latent):
                    ws = ws.unsqueeze(0).to(device)
                    lms, pose = model(ws)

                    np_vis = LatentLMDataset3.vis_results(ws, lms, G)

                    h, w, c = np_vis.shape
                    np_axis = draw_axis(
                        h, pose[0, 0].item(), pose[0, 1].item(), pose[0, 2].item()
                    )

                    np_vis = np.concatenate((np_vis, np_axis), axis=1)

                    video.append(np_vis)

                video = np.stack(video, axis=0)
                os.makedirs("sample", exist_ok=True)
                import mediapy as mp

                mp.write_video(f"sample/{video_name}_{index}.mp4", video, fps=30)

                if i == 10:
                    break
