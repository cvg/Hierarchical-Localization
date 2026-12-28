from lightglue import ALIKED as ALIKED_

from ..utils.base_model import BaseModel, BatchDict, ConfigDict, FeatureListDict


class ALIKED(BaseModel):
    default_conf: ConfigDict = {
        "model_name": "aliked-n16",
        "max_num_keypoints": -1,
        "detection_threshold": 0.2,
        "nms_radius": 2,
    }
    required_inputs: list[str] = ["image"]

    def _init(self, conf: ConfigDict) -> None:
        conf.pop("name")
        self.model = ALIKED_(**conf)

    def _forward(self, data: BatchDict) -> FeatureListDict:
        features = self.model(data)

        return {
            "keypoints": [f for f in features["keypoints"]],
            "keypoint_scores": [f for f in features["keypoint_scores"]],
            "descriptors": [f.t() for f in features["descriptors"]],
        }
