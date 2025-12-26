import torch
import torch.nn as nn
from models.layers import ConvLayer

class Latent2LatentsLMS6(nn.Module):
    def __init__(self, num_mlp=18, cond_chan=68):
        super(Latent2LatentsLMS6, self).__init__()
        ###  ---------------------------------------------------------------------
        self.input_channels = 512
        self.latent_channel = 512
        self.num_mlp = num_mlp
        self.cond_chanel = cond_chan
        self.emo_chanel = 8
        ### cond / original ws  ---------------------------------------------------------------------
        self.cond_mlps = nn.ModuleList()
        self.cond_mlps.append(
            ConvLayer(
                self.cond_chanel,
                self.latent_channel // 2,
                kernel_size=(3, 1),
                stride=(1, 1),
                padding=(1, 0),
                bias=False,
                act="none",
            )
        )
        self.cond_mlps.append(
            ConvLayer(
                self.cond_chanel,
                self.latent_channel // 2,
                kernel_size=(3, 1),
                stride=(1, 1),
                padding=(1, 0),
                bias=False,
                act="none",
            )
        )

        ### emotion ---------------------------------------------------------------------
        self.emo_mlps = nn.ModuleList()
        self.emo_mlps.append(
            nn.Sequential(
                ConvLayer(
                    self.emo_chanel + self.latent_channel // 2,
                    self.latent_channel // 2,
                    kernel_size=(1, 1),
                    stride=(1, 1),
                    padding=(0, 0),
                    bias=False,
                ),
                ConvLayer(
                    self.latent_channel // 2,
                    self.latent_channel // 2,
                    kernel_size=(1, 1),
                    stride=(1, 1),
                    padding=(0, 0),
                    bias=False,
                    act="none",
                ),
            )
        )
        self.emo_mlps.append(
            nn.Sequential(
                ConvLayer(
                    self.emo_chanel + self.latent_channel // 2,
                    self.latent_channel // 2,
                    kernel_size=(1, 1),
                    stride=(1, 1),
                    padding=(0, 0),
                    bias=False,
                ),
                ConvLayer(
                    self.latent_channel // 2,
                    self.latent_channel // 2,
                    kernel_size=(1, 1),
                    stride=(1, 1),
                    padding=(0, 0),
                    bias=False,
                    act="none",
                ),
            )
        )

        ### edit ws ---------------------------------------------------------------------
        self.edit_mlps = nn.ModuleList()
        for _ in range(self.num_mlp):
            self.edit_mlps.append(
                ConvLayer(
                    self.latent_channel,
                    self.latent_channel,
                    kernel_size=(3, 1),
                    stride=(1, 1),
                    padding=(1, 0),
                    bias=False,
                )
            )

        ### output mlp ---------------------------------------------------------------------
        self.fuse_mlps = nn.ModuleList()
        for _ in range(self.num_mlp):
            self.fuse_mlps.append(
                nn.Sequential(
                    ConvLayer(
                        self.latent_channel * 2,
                        self.latent_channel,
                        kernel_size=(1, 1),
                        stride=(1, 1),
                        padding=(0, 0),
                        bias=True,
                    ),
                    ConvLayer(
                        self.latent_channel,
                        self.latent_channel,
                        kernel_size=(1, 1),
                        stride=(1, 1),
                        padding=(0, 0),
                        bias=False,
                        act="none",
                    ),
                )
            )

    def forward(
        self,
        ws_edit,
        target_lms,
        cond_lms,
        emotion_code=None,
        scale=1.0,
    ):
        """
        ws_edit:
           dim - [bs, T, 18, 512]
        target_lms:
           dim - [bs, T, 68, 2]
        cond_lms:
           dim - [bs, T, 68, 2]
        out_latent: output stylegan's latent codes
           dim - [bs, T, 18, 512]
        """
        bs = ws_edit.size(0)
        T = ws_edit.size(1)
        ws_edit_ = ws_edit.permute(2, 0, 3, 1)  # [18, bs, 512, T]

        target_lms = target_lms.permute(0, 2, 1, 3)  # [bs, 68, T, 2]
        cond_lms = cond_lms.permute(0, 2, 1, 3)  # [bs, 68, T, 2]

        # import pdb; pdb.set_trace()
        # ['angry', 'contempt', 'disgust', 'fear', 'happy', 'sad', 'surprise']

        # for bs_idx in range(bs):
        #     if emotion_code[bs_idx].item() in [4,5]: # fear or happy
        #         print("fear or happy")
        #         # lips
        #         target_lms[bs_idx,49:54,:,1] = target_lms[bs_idx,49:54,:,1] + 0.02 * 2
        #         target_lms[bs_idx,60:65,:,1] = target_lms[bs_idx,60:65,:,1] + 0.02 * 2

        #     elif emotion_code[bs_idx].item() in [1,7]: # angry or surprise
        #         print("angry or surprise")
        #         # lips
        #         target_lms[bs_idx,49:54,:,1] = target_lms[bs_idx,49:54,:,1] + 0.008 + 0.02
        #         target_lms[bs_idx,60:65,:,1] = target_lms[bs_idx,60:65,:,1] + 0.008 + 0.02

        #     elif emotion_code[bs_idx].item() in [3,6]: # disgust, sad
        #         print("disgust and sad")
        #         # lip corners
        #         corners   = [48,54,60,64]
        #         corners_2 = [55,59,55,67]
        #         target_lms[bs_idx,corners,:,1]   = target_lms[bs_idx,corners,:,1]   + 0.04
        #         target_lms[bs_idx,corners_2,:,1] = target_lms[bs_idx,corners_2,:,1] + 0.03

        # residual to be set
        delta_lms = target_lms - cond_lms  # [bs, 68, T, 2]
        # linear transformation
        target_x = self.cond_mlps[0](delta_lms[..., 0:1])  # [bs, 256, T, 1]
        target_y = self.cond_mlps[1](delta_lms[..., 1:2])  # [bs, 256, T, 1]

        if torch.is_tensor(emotion_code):
            pass
            # emotion_input = self.repackage_label(emotion_code, size=(T, 1), num_classes=self.emo_chanel)
        else:
            emotion_code = torch.zeros(
                [bs, 1], dtype=torch.long, device=target_lms.device
            ).flatten()

        # set emotion to one hot
        emotion_input = self.repackage_label(
            emotion_code, size=(T, 1), num_classes=self.emo_chanel
        )  # [bs, num_classes, T, 1]

        # scaling with emotion edit scale
        emotion_input = emotion_input * scale

        # modification of reenactment
        target_x = target_x + self.emo_mlps[0](
            torch.cat([target_x, emotion_input], dim=1)
        )
        target_y = target_y + self.emo_mlps[1](
            torch.cat([target_y, emotion_input], dim=1)
        )

        # concat delta
        feat_in = torch.cat([target_x, target_y], dim=1)  # [bs, 512, T, 1]

        # editing
        out_latents = []
        for _, (edit_mlp, fuse_mlp, w_edit) in enumerate(
            zip(self.edit_mlps, self.fuse_mlps, ws_edit_)
        ):
            ### edit ---------------------------------------------------------------------
            edit = edit_mlp(w_edit.unsqueeze(3))  # [bs, 512, T, 1]

            ### fuse ---------------------------------------------------------------------
            fuse = torch.cat([feat_in, edit], dim=1)  # [bs, 1024, T, 1]
            fuse = fuse_mlp(fuse)[..., 0]  # [bs, 512, T]

            ### out ---------------------------------------------------------------------
            # residual
            out_latent = w_edit + fuse  # [bs, 512, T]
            out_latents.append(out_latent.permute(0, 2, 1))  # [bs, T, 512]

        # stack latent code
        out_latents = torch.stack(out_latents, dim=2)

        # concat original latent code if num_mlp != 18
        if self.num_mlp != 18:
            out_latents = torch.cat(
                [out_latents, ws_edit[:, :, self.num_mlp :, :]], dim=2
            )

        # return
        return out_latents  # [bs, T, 18, 512]

    @staticmethod
    def set_lms(lm_edit, lm_src):
        # set target lms
        lm_tgt = torch.zeros_like(lm_src, device=lm_src.device)

        # modify the inputs
        # preserve the edit[nose, lip upper, eye, eye brow]
        lm_tgt[:, :, 48:55, :] = lm_edit[:, :, 48:55, :]  # lip upper out
        # lm_tgt[:,:,60:65,:] = lm_edit[:,:,60:65,:] # lip upper in
        lm_tgt[:, :, 36:48, :] = lm_edit[:, :, 36:48, :]  # eye
        lm_tgt[:, :, 17:27, :] = lm_edit[:, :, 17:27, :]  # eye brow

        # preserve the original [contour, lip bottom, ]
        lm_tgt[:, :, 0:16, :] = lm_src[:, :, 0:16, :]  # contour
        lm_tgt[:, :, 27:36, :] = lm_src[:, :, 27:36, :]  # nose
        lm_tgt[:, :, 60:65, :] = lm_src[:, :, 60:65, :]  # lip upper in
        lm_tgt[:, :, 55:60, :] = lm_src[:, :, 55:60, :]  # lip bottom out
        lm_tgt[:, :, 65:68, :] = lm_src[:, :, 65:68, :]  # lip bottom in

        return lm_tgt

    @staticmethod
    def set_lms2(lm_edit, lm_src):
        # set target lms
        lm_tgt = torch.zeros_like(lm_src, device=lm_src.device)

        # modify the inputs
        # preserve the edit[eye, eye brow]
        lm_tgt[:, :, 36:48, :] = lm_edit[:, :, 36:48, :]  # eye
        lm_tgt[:, :, 17:27, :] = lm_edit[:, :, 17:27, :]  # eye brow

        # preserve the original [contour, lip bottom, ]
        lm_tgt[:, :, 0:16, :] = lm_src[:, :, 0:16, :]  # contour
        lm_tgt[:, :, 27:36, :] = lm_src[:, :, 27:36, :]  # nose
        lm_tgt[:, :, 48:55, :] = lm_src[:, :, 48:55, :]  # lip upper out
        lm_tgt[:, :, 60:65, :] = lm_src[:, :, 60:65, :]  # lip upper in
        lm_tgt[:, :, 55:60, :] = lm_src[:, :, 55:60, :]  # lip bottom out
        lm_tgt[:, :, 65:68, :] = lm_src[:, :, 65:68, :]  # lip bottom in

        return lm_tgt

    @staticmethod
    def repackage_label(label, size, num_classes=8):
        label = nn.functional.one_hot(label, num_classes=num_classes)
        return (
            label.unsqueeze(2).unsqueeze(2).tile(1, 1, size[0], size[1])
        )  # [bs, num_classes, T, 1]

    @staticmethod
    def str2label(label):
        edit_dicts = {
            "neutral": 0,
            "angry": 1,
            "contempt": 2,
            "disgust": 3,
            "fear": 4,
            "happy": 5,
            "sad": 6,
            "surprise": 7,
        }
        # check if type is list
        if isinstance(label, list):
            labels = label

        elif isinstance(label, str):
            labels = [label]
        tmp = [edit_dicts[label] for label in labels]
        out_labels = torch.LongTensor(tmp)
        return out_labels

