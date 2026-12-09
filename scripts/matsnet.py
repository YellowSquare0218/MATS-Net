import torch
from torch import nn
from torch.nn import functional as F

from convnext import ConvNeXt3d
from prepare_roi import CLINICAL, MODALITIES, ROI


ABLATIONS = ("without_t_head", "without_nodal_head", "without_auxiliary_heads",
             "without_clinical", "without_roi", "without_modality_embedding")
MULTIMODAL = ("matsnet", *ABLATIONS, "resnet18", "swin")
T2_MODELS = ("distilled_t2", "convnext_t2", "separate_convnext_t2", "resnet18_t2", "swin_t2")
VARIANTS = (*MULTIMODAL, "image_only", "image_roi", "image_clinical", *MODALITIES, *T2_MODELS)


def inputs(variant):
    mods = MODALITIES
    if variant in MODALITIES:
        mods = (variant,)
    elif variant in T2_MODELS:
        mods = ("T2W",)
    features = ()
    if (variant in MULTIMODAL and variant != "without_roi") or variant == "image_roi":
        features += ROI
    if (variant in MULTIMODAL and variant != "without_clinical") or variant == "image_clinical":
        features += CLINICAL
    return mods, features


def head(size, hidden, classes, dropout):
    return nn.Sequential(nn.LayerNorm(size), nn.Linear(size, hidden), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(hidden, classes))


def build_backbone(variant, channels):
    if variant.startswith(("resnet18", "swin")):
        from comparators import ResNet18Features, SwinSmallFeatures
        cls = ResNet18Features if variant.startswith("resnet18") else SwinSmallFeatures
    else:
        cls = ConvNeXt3d
    return cls(in_chans=channels, num_classes=2)


class StagingModel(nn.Module):
    def __init__(self, variant):
        super().__init__()
        mods, features = inputs(variant)
        self.encoder = build_backbone(variant, len(mods))
        self.regularized = variant in MULTIMODAL
        self.use_embedding = self.regularized and variant != "without_modality_embedding"
        self.structured = None
        self.t_head = None
        self.node_head = None
        width = 768
        if self.use_embedding:
            self.embedding = nn.Parameter(torch.randn(len(mods), width) * 0.02)
            self.gamma = nn.Parameter(torch.zeros(1))
            self.image_norm = nn.LayerNorm(width)
        if features:
            self.structured = nn.Sequential(nn.LayerNorm(len(features)), nn.Linear(len(features), 96),
                                            nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 96), nn.GELU())
            width += 96
            self.encoder.head = nn.Identity()
            self.classifier = head(width, 384, 2, 0.3)
        if self.regularized and variant not in ("without_t_head", "without_auxiliary_heads"):
            self.t_head = head(width, 192, 4, 0.2)
        if self.regularized and variant not in ("without_nodal_head", "without_auxiliary_heads"):
            self.node_head = head(width, 192, 3, 0.2)

    def forward(self, image, structured):
        features = self.encoder.forward_features(image)
        if self.use_embedding:
            weights = (self.image_norm(features) @ self.embedding.T / 768 ** 0.5).softmax(dim=1)
            features = features + self.gamma * (weights @ self.embedding)
        if self.structured is None:
            return self.encoder.head(features), features
        features = torch.cat((features, self.structured(structured)), dim=1)
        return self.classifier(features), features


def masked_modalities(image):
    keep = torch.rand(image.shape[:2], device=image.device) >= 0.10
    missing = (~keep.any(dim=1)).nonzero(as_tuple=True)[0]
    keep[missing, torch.randint(keep.shape[1], (missing.numel(),), device=image.device)] = True
    return image * keep[:, :, None, None, None]


def contrastive(features, stages):
    same = stages[:, None] == stages[None, :]
    diagonal = torch.eye(len(stages), dtype=torch.bool, device=stages.device)
    positive = same & ~diagonal
    counts = positive.sum(dim=1)
    valid = counts > 0
    if not valid.any():
        return features.sum() * 0
    z = F.normalize(features, dim=1)
    similarity = z @ z.T / 0.12
    denom = similarity.masked_fill(diagonal, -torch.inf).logsumexp(dim=1)
    mean_positive = (similarity * positive).sum(dim=1)[valid] / counts[valid]
    return (denom[valid] - mean_positive).mean()


def two_view_ce(layer, full, masked, targets):
    valid = targets >= 0
    if not valid.any():
        return full.sum() * 0
    return F.cross_entropy(layer(full[valid]), targets[valid]) + 0.5 * F.cross_entropy(
        layer(masked[valid]), targets[valid]
    )


def objective(model, image, structured, labels, stages, nodes, teacher, epoch, distilled):
    logits, full = model(image, structured)
    loss = F.cross_entropy(logits, labels)
    if distilled:
        teacher = teacher.clamp(1e-4, 1 - 1e-4)
        distribution = torch.stack((1 - teacher, teacher), dim=1)
        return loss + 0.3 * 4 * F.kl_div(F.log_softmax(logits / 2, dim=1), distribution, reduction="batchmean")
    if epoch <= 8 or not model.regularized:
        return loss
    logits_masked, masked = model(masked_modalities(image), structured)
    loss = loss + 0.12 * F.cross_entropy(logits_masked, labels)
    loss = loss + 0.12 * 4 * F.kl_div(
        F.log_softmax(logits_masked / 2, dim=1),
        F.softmax(logits.detach() / 2, dim=1),
        reduction="batchmean",
    )
    loss = loss + 0.01 * F.mse_loss(F.normalize(masked, dim=1), F.normalize(full.detach(), dim=1))
    loss = loss + 0.015 * contrastive(full, stages)
    if model.t_head is not None:
        loss = loss + 0.12 * two_view_ce(model.t_head, full, masked, stages)
    if model.node_head is not None:
        loss = loss + 0.04 * two_view_ce(model.node_head, full, masked, nodes)
    return loss
