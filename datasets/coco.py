# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
COCO dataset which returns image_id for evaluation.

Mostly copy-paste from https://github.com/pytorch/vision/blob/13b35ff/references/detection/coco_utils.py
"""
from pathlib import Path

import torch
import torch.utils.data
import torchvision
from pycocotools import mask as coco_mask

import datasets.transforms as T


class CocoDetection(torchvision.datasets.CocoDetection):
    # def __init__(self, img_folder, ann_file, transforms, return_masks):
    #     super(CocoDetection, self).__init__(img_folder, ann_file)
    #     self._transforms = transforms
    #     self.prepare = ConvertCocoPolysToMask(return_masks)
    
    def __init__(self, img_folder, ann_file, transforms, return_masks, coco_dict=None):
        super(CocoDetection, self).__init__(img_folder, ann_file)
        self._transforms = transforms
        # 这里把 coco_dict 传给真正的处理类
        self.prepare = ConvertCocoPolysToMask(return_masks, coco_dict)
        
    # def __getitem__(self, idx):
    #     img, target = super(CocoDetection, self).__getitem__(idx)
    #     image_id = self.ids[idx]
    #     target = {'image_id': image_id, 'annotations': target}
    #     img, target = self.prepare(img, target)
    #     if self._transforms is not None:
    #         img, target = self._transforms(img, target)
    #         return img, target

    def __getitem__(self, idx):
        img, target = super(CocoDetection, self).__getitem__(idx)
        image_id = self.ids[idx]
        target = {'image_id': image_id, 'annotations': target}
    
        img, target = self.prepare(img, target) # 执行第一步，埋下 ID
    
        if self._transforms is not None:
            img, target = self._transforms(img, target) # 执行第二步，ID 随框裁剪
        
        # === 现在开始构建真正的关系矩阵 ===
        # 此时 target['ann_ids'] 里是当前图片中剩下的所有物体的原始 ID
        current_ids = target['ann_ids'].tolist()
        # 建立【原始ID -> 当前Tensor索引】的映射表
        id_to_idx = {ann_id: i for i, ann_id in enumerate(current_ids)}
    
        combined_rels = []
    
        # 1. 处理 Speaking 关系 (从全局 JSON 查找)
        # 只有当 sub 和 obj 都在当前的 id_to_idx 中（即都没被切掉），才保留
        for rel in self.prepare.coco_dict.get('relations', []):
            s_id, o_id = rel['subject_id'], rel['object_id']
            if s_id in id_to_idx and o_id in id_to_idx:
                combined_rels.append([id_to_idx[s_id], id_to_idx[o_id], 1])
    
        # 2. 处理 Same Person 关系 (利用 character_ids)
        char_ids = target['character_ids'].tolist()
        labels = target['labels'].tolist()
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if labels[i] == 1 and labels[j] == 1: # 假设 1 是 Body
                    if char_ids[i] != -1 and char_ids[i] == char_ids[j]:
                        combined_rels.append([i, j, 2])
                        combined_rels.append([j, i, 2])
                    
        target['rels'] = torch.as_tensor(combined_rels, dtype=torch.long)
        return img, target

def convert_coco_poly_to_mask(segmentations, height, width):
    masks = []
    for polygons in segmentations:
        rles = coco_mask.frPyObjects(polygons, height, width)
        mask = coco_mask.decode(rles)
        if len(mask.shape) < 3:
            mask = mask[..., None]
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        mask = mask.any(dim=2)
        masks.append(mask)
    if masks:
        masks = torch.stack(masks, dim=0)
    else:
        masks = torch.zeros((0, height, width), dtype=torch.uint8)
    return masks


class ConvertCocoPolysToMask(object):
    def __init__(self, return_masks=False, coco_dict=None):# ！！！增加 coco_dict 参数
        self.return_masks = return_masks
        self.coco_dict = coco_dict # ！！！存下来，这样 __call__ 就能访问到了

    def __call__(self, image, target):
        w, h = image.size

        image_id = target["image_id"]
        image_id = torch.tensor([image_id])

        anno = target["annotations"]

        anno = [obj for obj in anno if 'iscrowd' not in obj or obj['iscrowd'] == 0]

        boxes = [obj["bbox"] for obj in anno]
        # guard against no boxes via resizing
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        if self.return_masks:
            segmentations = [obj["segmentation"] for obj in anno]
            masks = convert_coco_poly_to_mask(segmentations, h, w)

        keypoints = None
        if anno and "keypoints" in anno[0]:
            keypoints = [obj["keypoints"] for obj in anno]
            keypoints = torch.as_tensor(keypoints, dtype=torch.float32)
            num_keypoints = keypoints.shape[0]
            if num_keypoints:
                keypoints = keypoints.view(num_keypoints, -1, 3)

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]
        if self.return_masks:
            masks = masks[keep]
        if keypoints is not None:
            keypoints = keypoints[keep]

        target = {}
        target["boxes"] = boxes
        target["labels"] = classes
        if self.return_masks:
            target["masks"] = masks
        target["image_id"] = image_id
        if keypoints is not None:
            target["keypoints"] = keypoints

        # for conversion to coco api
        area = torch.tensor([obj["area"] for obj in anno])
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])
        target["area"] = area[keep]
        target["iscrowd"] = iscrowd[keep]

        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])
        
        # ！！！新增：处理关系
        rels = []
        if 'relations' in self.coco_dict: # 假设我们在初始化时存了全局关系
            # 我们需要建立一个从 COCO ann_id 到当前图像中 list 索引的映射
            # 因为模型内部只认识 0, 1, 2... 这种相对索引
            ann_id_to_idx = {ann['id']: i for i, ann in enumerate(anno)}
        
            image_id = target['image_id']
            # 找出属于这张图的所有关系
            for rel in self.coco_dict['relations']:
                sub_id = rel['subject_id']
                obj_id = rel['object_id']
                if sub_id in ann_id_to_idx and obj_id in ann_id_to_idx:
                    rels.append([ann_id_to_idx[sub_id], ann_id_to_idx[obj_id]])

        target['rels'] = torch.as_tensor(rels, dtype=torch.long) if len(rels) > 0 else torch.zeros((0, 2), dtype=torch.long)
        
        # 在 ConvertCocoPolysToMask.__call__ 结尾处添加：
        target["ann_ids"] = torch.tensor([obj["id"] for obj in anno], dtype=torch.long)[keep]
        target["character_ids"] = torch.tensor([obj.get("character_id", -1) for obj in anno], dtype=torch.long)[keep]

        return image, target


def make_coco_transforms(image_set):

    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]

    if image_set == 'train':
        return T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomSelect(
                T.RandomResize(scales, max_size=1333),
                T.Compose([
                    T.RandomResize([400, 500, 600]),
                    T.RandomSizeCrop(384, 600),
                    T.RandomResize(scales, max_size=1333),
                ])
            ),
            normalize,
        ])

    if image_set == 'val':
        return T.Compose([
            T.RandomResize([800], max_size=1333),
            normalize,
        ])

    raise ValueError(f'unknown {image_set}')


def build(image_set, args):
    root = Path(args.coco_path)
    assert root.exists(), f'provided COCO path {root} does not exist'
    mode = 'instances'
    PATHS = {
        "train": (root / "train2017", root / "annotations" / f'{mode}_train2017.json'),
        "val": (root / "val2017", root / "annotations" / f'{mode}_val2017.json'),
    }

    img_folder, ann_file = PATHS[image_set]
    # ！！！找到这一行左右：
    # dataset = CocoDetection(img_folder, ann_file, transforms=make_coco_transforms(image_set), return_masks=args.masks)
    
    # 将其修改为：
    # 1. 先加载 coco 对象
    from pycocotools.coco import COCO
    coco_api = COCO(ann_file) 
    
    # 2. 创建 dataset，并将 coco_api.dataset (这就是完整的 JSON 内容) 传给 prepare
    dataset = CocoDetection(
        img_folder, 
        ann_file, 
        transforms=make_coco_transforms(image_set), 
        return_masks=args.masks,
        coco_dict=coco_api.dataset # 传入完整的 JSON 字典，包含 relations
    )
    return dataset
