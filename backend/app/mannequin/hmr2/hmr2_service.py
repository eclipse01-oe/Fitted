import torch

from models.hmr2.hmr2.configs import get_config
from models.hmr2.hmr2.models import HMR2
from models.hmr2.hmr2.datasets.vitdet_dataset import ViTDetDataset
from models.hmr2.hmr2.utils import recursive_to

import app.config.settings as settings


class HMR2Model:
    """
    Wrapper around the HMR2 model.

    Responsibilities:
        - Load the model once
        - Move it to the correct device
    """

    def __init__(self):

        config_path = settings.hmr2_config()
        checkpoint_path = settings.hmr2_ckpt()

        self.cfg = get_config(
            str(config_path),
            update_cachedir=True,
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = HMR2.load_from_checkpoint(
            str(checkpoint_path),
            cfg=self.cfg,
            strict=False,
            weights_only=False,
        )

        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, cv_img, boxes):
        """
        Run HMR2 inference.

        Input:
        -
            cv_img:
            OpenCV BGR image as a NumPy array.

        boxes:
            Person bounding boxes used by ViTDetDataset.

            Expected shape is approximately:

                (N, 4)

            where N is the number of detected people.

        Return:
        -
            A dictionary containing the HMR2 model output:
                'pred_cam'
                'pred_smpl_params'
                'pred_cam_t'
                'focal_length'
                'pred_keypoints_3d'
                'pred_vertices'
                'pred_keypoints_2d'
        """

        dataset = ViTDetDataset(self.cfg, cv_img, boxes)
        loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
        batch = next(iter(loader))

        batch = recursive_to(batch, self.device)

        result = self.model(batch)

        return result

        
    @property
    def faces(self):
        """
        Return the SMPL triangular face topology and HMR2 config.

        Returns
        -------
        tuple
            (
                faces,
                config
            )

        faces:
            SMPL mesh topology.

        config:
            HMR2 configuration object.
        """
        return self.model.smpl.faces
