import torchvision.ops as ops
from torchvision import models
# 如果你的环境有 timm 库，推荐使用它，没有的话用 torchvision
try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DETR model and criterion classes.
"""
import torch
import torch.nn.functional as F
from torch import nn

from util import box_ops
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized)

from .backbone import build_backbone
from .matcher import build_matcher
from .segmentation import (DETRsegm, PostProcessPanoptic, PostProcessSegm,
                           dice_loss, sigmoid_focal_loss)
from .transformer import build_transformer


class DETR(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbone, transformer, num_classes, num_queries, aux_loss=False):
        """ Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
        self.backbone = backbone
        self.aux_loss = aux_loss
        
        # --- ！！！新增：关系预测头 ---
        # 输入是两个物体的特征拼接，所以维度是 hidden_dim * 2
        # 输出是 2 维：[无关系, 属于]
        # self.rel_embed = MLP(hidden_dim * 2, hidden_dim, 2, 3)
        
        # --- 新增：初始化 ViT 提取器 ---
        if HAS_TIMM:
            # 使用 MAE 预训练的权重 (通常带有 'mae' 后缀)
            # vit_tiny_patch16_224.mae 或者是 vit_small_patch16_224.mae
            model_name = 'vit_tiny_patch16_224.augreg_in21k_ft_in1k' 
            print(f"-> Loading MAE Pretrained ViT: {model_name}")
            self.visual_encoder = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.visual_dim = 192 # vit_tiny 的维度

            # 显式开启梯度（模仿 Magi 全参数微调）
            for param in self.visual_encoder.parameters():
                param.requires_grad = True 
            self.visual_encoder.train()
            print("-> Status: ViT Trainable (MAE Weights)")
        else:
            # 兜底方案：ResNet18:如果没有 timm，用预训练的 ResNet18 代替，逻辑是一样的
            resnet = models.resnet18(pretrained=True)
            self.visual_encoder = torch.nn.Sequential(*(list(resnet.children())[:-1]))
            self.visual_dim = 512
           # 如果是兜底方案，通常建议也开启微调
            for param in self.visual_encoder.parameters():
                param.requires_grad = True
            print("-> timm not found, using Trainable ResNet18")
        
        # --- 更新关系头输入维度 ---
        hidden_dim = transformer.d_model # 256
        # 说话人头：只用 DETR Query [256*2]
        self.rel_speaker = MLP(hidden_dim * 2, hidden_dim, 2, 3)
        # 聚类头：使用 DETR Query + ViT 外观特征 [(256+visual_dim)*2]
        self.rel_cluster = MLP((hidden_dim + self.visual_dim) * 2, hidden_dim, 2, 3)

    def forward(self, samples: NestedTensor):
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

            It returns a dict with the following elements:
               - "pred_logits": the classification logits (including no-object) for all queries.
                                Shape= [batch_size x num_queries x (num_classes + 1)]
               - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                               (center_x, center_y, height, width). These values are normalized in [0, 1],
                               relative to the size of each individual image (disregarding possible padding).
                               See PostProcess for information on how to retrieve the unnormalized bounding box.
               - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                                dictionnaries containing the two above keys for each decoder layer.
        """
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, pos = self.backbone(samples)

        src, mask = features[-1].decompose()
        assert mask is not None
        hs = self.transformer(self.input_proj(src), mask, self.query_embed.weight, pos[-1])[0]

        # 基础预测输出
        outputs_class = self.class_embed(hs)
        outputs_coord = self.bbox_embed(hs).sigmoid() # 预测框 [B, 100, 4]
        
        # --- 新增：ViT 视觉特征提取 (仅用于聚类头) ---
        # 我们使用最后一层预测的框来提取视觉特征。
        # 注意：为了节省显存和计算量，通常只在最后一层提取一次视觉特征，用于辅助各层的聚类预测。
        batch_size = hs.shape[1]
        img_h, img_w = samples.tensors.shape[-2:]
        
        # 将归一化坐标转换为绝对像素坐标以进行 RoI Align
        last_coords = outputs_coord[-1] # [B, 100, 4] (cx, cy, w, h)
        boxes_pixel = box_ops.box_cxcywh_to_xyxy(last_coords)
        boxes_pixel = boxes_pixel * torch.tensor([img_w, img_h, img_w, img_h], device=last_coords.device)
        
        # --- 修正后的 RoI 准备逻辑 ---
        # 确保坐标是 [B, N, 4] 且为 float32
        boxes_pixel = boxes_pixel.float() 
        
        # 构造 RoI 列表
        rois = []
        for i in range(batch_size):
            # 强制确保每一项都是 [100, 4]
            cur_boxes = boxes_pixel[i].view(-1, 4) 
            rois.append(cur_boxes)
        
        # 执行 RoI Align
        crops = ops.roi_align(samples.tensors, rois, output_size=(224, 224), spatial_scale=1.0)
        
        # # 准备 RoI 列表并提取 Crop
        # rois = [boxes_pixel[i] for i in range(batch_size)]
        
        # # ops.roi_align 来自 torchvision.ops
        # crops = ops.roi_align(samples.tensors, rois, output_size=(224, 224), spatial_scale=1.0)
        
        # # 提取视觉外观特征 (Visual Encoder 是你在 __init__ 中初始化的 ViT 或 ResNet)
        # with torch.no_grad():
        #     visual_feats = self.visual_encoder(crops) # [B*100, visual_dim]
        # 修改后 (为了反向传播更新 ViT)
        visual_feats = self.visual_encoder(crops)
        
        visual_feats = visual_feats.view(batch_size, self.num_queries, -1) # [B, 100, visual_dim]

        # # --- ！！！重点：定义一个计算关系的函数，方便多层复用 ---
        # def compute_rel(hs_layer):
        #     b, n, c = hs_layer.shape
        #     visual_i = hs_layer.unsqueeze(2).expand(b, n, n, c)
        #     visual_j = hs_layer.unsqueeze(1).expand(b, n, n, c)
        #     pair_features = torch.cat([visual_i, visual_j], dim=-1)
        #     return self.rel_embed(pair_features)
        
        # 1. 说话人关联：仅依赖隐层特征 (hs)，关注空间位置
        def compute_speaker_rel(hs_layer):
            b, n, c = hs_layer.shape
            feat_i = hs_layer.unsqueeze(2).expand(b, n, n, c)
            feat_j = hs_layer.unsqueeze(1).expand(b, n, n, c)
            pair_features = torch.cat([feat_i, feat_j], dim=-1)
            return self.rel_speaker(pair_features)

        # 2. 角色聚类：依赖隐层特征 + 视觉外观特征 (Magi 风格)
        def compute_cluster_rel(hs_layer, vis_feats):
            b, n, c = hs_layer.shape
            # 拼接 DETR Query 与 ViT 外观向量
            combined_feat = torch.cat([hs_layer, vis_feats], dim=-1)
            c_combined = combined_feat.shape[-1]
            
            feat_i = combined_feat.unsqueeze(2).expand(b, n, n, c_combined)
            feat_j = combined_feat.unsqueeze(1).expand(b, n, n, c_combined)
            pair_features = torch.cat([feat_i, feat_j], dim=-1)
            return self.rel_cluster(pair_features)

        # # 最后一层的关系预测
        # outputs_rel = compute_rel(hs[-1])
        
        # 最后一层的双头关系预测
        outputs_rel_speaker = compute_speaker_rel(hs[-1])
        outputs_rel_cluster = compute_cluster_rel(hs[-1], visual_feats)

        out = {
            'pred_logits': outputs_class[-1], 
            'pred_boxes': outputs_coord[-1], 
            'pred_rels_speaker': outputs_rel_speaker, # 说话人分支输出
            'pred_rels_cluster': outputs_rel_cluster,  # 聚类分支输出
            'visual_feats': visual_feats # <--- 加上这一行！
        }

#         if self.aux_loss:
#             # 这里的修改非常关键：我们需要把每一层的关系预测都塞进 aux_outputs
#             # 原本的 self._set_aux_loss 只处理 class 和 box，我们需要改写它或者手动处理
#             out['aux_outputs'] = []
#             for i in range(len(outputs_class) - 1):
#                 # 对每一层计算关系
#                 rel_i = compute_rel(hs[i])
#                 out['aux_outputs'].append({
#                     'pred_logits': outputs_class[i],
#                     'pred_boxes': outputs_coord[i],
#                     'pred_rels': rel_i  # 新增
#                 })
                
        # 处理辅助损失 (Auxiliary Losses)
        if self.aux_loss:
            out['aux_outputs'] = []
            for i in range(len(outputs_class) - 1):
                # 每一层都进行解耦的双头预测
                rel_s_i = compute_speaker_rel(hs[i])
                rel_c_i = compute_cluster_rel(hs[i], visual_feats)
                
                out['aux_outputs'].append({
                    'pred_logits': outputs_class[i],
                    'pred_boxes': outputs_coord[i],
                    'pred_rels_speaker': rel_s_i,
                    'pred_rels_cluster': rel_c_i,
                    'visual_feats': visual_feats # <--- 必须传出这个，否则 Criterion 拿不到特征
                })
        
        return out

    # ！！！这个方法由于上面的改动，已经用不到了
    # @torch.jit.unused
    # def _set_aux_loss(self, outputs_class, outputs_coord):
    #     # this is a workaround to make torchscript happy, as torchscript
    #     # doesn't support dictionary with non-homogeneous values, such
    #     # as a dict having both a Tensor and a list.
    #     return [{'pred_logits': a, 'pred_boxes': b}
    #             for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]


class SetCriterion(nn.Module):
    """ This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {'loss_ce': loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """
        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses

    def loss_relations(self, outputs, targets, indices, num_boxes):
        # 提取预测结果
        pred_speaker = outputs['pred_rels_speaker'] # [B, 100, 100, 2]
        pred_cluster = outputs['pred_rels_cluster'] # [B, 100, 100, 2]
        
        device = pred_speaker.device
        # 构造目标 Tensor，默认为 0 (无关系)
        target_speaker = torch.zeros(pred_speaker.shape[:3], dtype=torch.long, device=device)
        target_cluster = torch.zeros(pred_cluster.shape[:3], dtype=torch.long, device=device)
    
        for i, (index_i, target) in enumerate(zip(indices, targets)):
            src_idx, tgt_idx = index_i
            # 建立匹配映射：GT 索引 -> 预测 Query 索引
            gt_to_query = {t.item(): s.item() for s, t in zip(src_idx, tgt_idx)}
        
            # 读取从 coco.py 传过来的重映射关系 rels: [sub_idx, obj_idx, label]
            if 'rels' in target and len(target['rels']) > 0:
                for rel in target['rels']:
                    sub_gt, obj_gt, label = rel.tolist()
                    # 只有当两个物体都被成功匹配到 Query 时才计算 Loss
                    if sub_gt in gt_to_query and obj_gt in gt_to_query:
                        q_sub, q_obj = gt_to_query[sub_gt], gt_to_query[obj_gt]
                        
                        if label == 1: # Speaking 关系 (Text -> Body)
                            target_speaker[i, q_sub, q_obj] = 1
                        elif label == 2: # SamePerson 关系 (Body <-> Body)
                            target_cluster[i, q_sub, q_obj] = 1
                            target_cluster[i, q_obj, q_sub] = 1 # 聚类通常是双向的

        # 计算交叉熵 Loss，通常关系矩阵非常稀疏，建议给 label 0 较小的权重 (如 0.1)
        weight = torch.tensor([0.1, 1.0], device=device)
        loss_speaker = F.cross_entropy(pred_speaker.view(-1, 2), target_speaker.view(-1), weight=weight)
        loss_cluster = F.cross_entropy(pred_cluster.view(-1, 2), target_cluster.view(-1), weight=weight)
    
        return {'loss_rel_speaker': loss_speaker, 'loss_rel_cluster': loss_cluster}
    
    def loss_contrastive(self, outputs, targets, indices, num_boxes):
        """
        监督对比损失 (Supervised Contrastive Loss)
        """
        if 'visual_feats' not in outputs:
            return {'loss_contrastive': torch.tensor(0.0, device=outputs['pred_logits'].device)}
        
        src_visual_feats = outputs['visual_feats'] # [B, 100, 192]
        device = src_visual_feats.device

        matched_embeddings = []
        matched_char_ids = []

        # for i, (index_i, target) in enumerate(zip(targets, indices)): # 修正：这里用 targets 和 indices
        for i, (index_i, target) in enumerate(zip(indices, targets)):
            src_idx, tgt_idx = index_i
            # 确保 key 名与你数据集输出一致 (你之前 debug 是 'character_ids')
            char_key = 'character_ids' if 'character_ids' in target else 'char_ids'
            
            if char_key in target:
                char_ids = target[char_key]
                for s, t in zip(src_idx, tgt_idx):
                    c_id = char_ids[t].item()
                    if c_id != -1: 
                        matched_embeddings.append(src_visual_feats[i, s])
                        matched_char_ids.append(c_id)

        # 对比损失至少需要两个样本，且至少有一对正样本
        if len(matched_char_ids) < 2:
            return {'loss_contrastive': torch.tensor(0.0, device=device)}

        embeddings = torch.stack(matched_embeddings) 
        labels = torch.tensor(matched_char_ids, device=device)

        loss_con = self.loss_supervised_contrastive_logic(embeddings, labels)
        return {'loss_contrastive': loss_con}

    def loss_supervised_contrastive_logic(self, embeddings, labels, temperature=0.07):
        # 1. 特征归一化 (Unit Hyper-sphere)
        embeddings = F.normalize(embeddings, dim=1)
        
        # 2. 计算相似度矩阵
        logits = torch.matmul(embeddings, embeddings.T) / temperature
        
        # 3. 构造 Mask
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(embeddings.device)
        
        # 排除对角线（自比较）
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1, 
            torch.arange(labels.shape[0]).view(-1, 1).to(embeddings.device), 0
        )
        mask = mask * logits_mask
        
        # 如果这个 batch 里恰好所有角色都不同，没有正样本对，直接返回 0
        if mask.sum() == 0:
            return torch.tensor(0.0, device=embeddings.device)

        # 4. 数值稳定性处理 (Log-Sum-Exp Trick)
        # 只需要在这里处理一次即可，确保 exp 计算前 logits <= 0
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach() 
        
        # 5. 计算 Log-Probability
        exp_logits = torch.exp(logits) * logits_mask
        # sum(1) 后的结果加上 1e-6 也是为了防止 log(0) 导致溢出
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        # 6. 计算所有正样本对的平均 log 概率 (Contrastive Learning)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
        return -mean_log_prob_pos.mean()

    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the masks: the focal loss and the dice loss.
           targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # upsample predictions to the target size
        src_masks = interpolate(src_masks[:, None], size=target_masks.shape[-2:],
                                mode="bilinear", align_corners=False)
        src_masks = src_masks[:, 0].flatten(1)

        target_masks = target_masks.flatten(1)
        target_masks = target_masks.view(src_masks.shape)
        losses = {
            "loss_mask": sigmoid_focal_loss(src_masks, target_masks, num_boxes),
            "loss_dice": dice_loss(src_masks, target_masks, num_boxes),
        }
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'masks': self.loss_masks,
            # --- 关键修正：在这里添加 rels 的映射 ---
            'rels': self.loss_relations,
            # 'relations': self.loss_relations  # ！！！必须增加这一行
            'contrastive': self.loss_contrastive, # <--- 新增
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == 'masks':
                        # Intermediate masks losses are too costly to compute, we ignore them.
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses


class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = F.softmax(out_logits, -1)
        scores, labels = prob[..., :-1].max(-1)

        # convert to [x0, y0, x1, y1] format
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        results = [{'scores': s, 'labels': l, 'boxes': b} for s, l, b in zip(scores, labels, boxes)]

        return results


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build(args):
    # the `num_classes` naming here is somewhat misleading.
    # it indeed corresponds to `max_obj_id + 1`, where max_obj_id
    # is the maximum id for a class in your dataset. For example,
    # COCO has a max_obj_id of 90, so we pass `num_classes` to be 91.
    # As another example, for a dataset that has a single class with id 1,
    # you should pass `num_classes` to be 2 (max_obj_id + 1).
    # For more details on this, check the following discussion
    # https://github.com/facebookresearch/detr/issues/108#issuecomment-650269223
    
    # 之前的错误，忽略：这里修改，修改代码中的参数，还是前文所说，网上一般其他教程都是目标数+1，但是我直接设置为待识别的目标数就可以训练，我也不知道为什么。
    # 之前没有＋1没有测到text，这次加上重新试一下
    num_classes = 4 if args.dataset_file != 'coco' else 4
    if args.dataset_file == "coco_panoptic":
        # for panoptic, we just add a num_classes that is large enough to hold
        # max_obj_id + 1, but the exact value doesn't really matter
        num_classes = 4
    
    device = torch.device(args.device)

    backbone = build_backbone(args)

    transformer = build_transformer(args)

    model = DETR(
        backbone,
        transformer,
        num_classes=num_classes,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
    )
    if args.masks:
        model = DETRsegm(model, freeze_detr=(args.frozen_weights is not None))
    matcher = build_matcher(args)
    weight_dict = {'loss_ce': 1, 'loss_bbox': args.bbox_loss_coef}
    weight_dict['loss_giou'] = args.giou_loss_coef
    
    # # ！！！新增：给关系匹配损失设定权重
    # # 建议设为 1 或者 2。如果训练发现连线总是不准，可以适当调大这个数字。
    # weight_dict['loss_rel'] = 2.0
    
    weight_dict['loss_rel_speaker'] = 1.0 # 建议初始设为 1.0
    weight_dict['loss_rel_cluster'] = 1.0 # 建议初始设为 1.0
    weight_dict['loss_contrastive'] = 0.5 # <--- 建议先从 0.5 开始，因为它量级较大
    
    if args.masks:
        weight_dict["loss_mask"] = args.mask_loss_coef
        weight_dict["loss_dice"] = args.dice_loss_coef
    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    # losses = ['labels', 'boxes', 'cardinality', 'relations'] # ！！！注册新损失：告诉模型：你现在多了一个“连线”任务
    # 将 contrastive 加入 losses 列表
    losses = ['labels', 'boxes', 'cardinality', 'rels', 'contrastive']
    
    if args.masks:
        losses += ["masks"]
    criterion = SetCriterion(num_classes, matcher=matcher, weight_dict=weight_dict,
                             eos_coef=args.eos_coef, losses=losses)
    criterion.to(device)
    postprocessors = {'bbox': PostProcess()}
    if args.masks:
        postprocessors['segm'] = PostProcessSegm()
        if args.dataset_file == "coco_panoptic":
            is_thing_map = {i: i <= 90 for i in range(201)}
            postprocessors["panoptic"] = PostProcessPanoptic(is_thing_map, threshold=0.85)

    return model, criterion, postprocessors
