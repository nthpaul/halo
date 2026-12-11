"""Render one retargeting item as the model's user message."""

import logging

from items import Item
from kinematics import Chain, to_mjcf
from score import SCORING

logger = logging.getLogger(__name__)

TEMPLATE = """\
Write a joint retargeting map from a SOURCE robot leg to a TARGET robot leg.

Both are left legs, written as MuJoCo MJCF body chains (radians, meters):
- Each <body> is a child of the body enclosing it. The root is the pelvis: x forward, y left, z up, shared by both robots.
- A body sits in its parent frame at pos with orientation quat (w x y z; identity when absent).
- A joint turns its body about axis, given in that body's frame, by the angle (q - ref); ref is 0 when absent. \
range is the joint's limits on q.
- link="thigh", "shank" and "foot" mark the three links that are compared.

Same pose: the rest pose has every joint at q = ref. For a marked link L, D_L(q) = R_L(q) R_L(rest)^T is its rotation \
away from rest, in the pelvis frame. A target pose matches a source pose when D_L is equal for thigh, shank and foot. \
An exact match may not exist (different joint order, axes, count or limits); get as close as you can.

{scoring}

SOURCE
{source}

TARGET
{target}

Reason as needed, then end your answer with one ```python code block that defines \
`retarget(q_src: dict[str, float]) -> dict[str, float]`. q_src holds an angle for every source joint name; return a \
float for every target joint name and no other key. Import only math and numpy. Target angles are clipped to the \
target ranges for you. retarget is called once per pose on 256 poses, and all 256 calls together must finish within \
60 s on one CPU core, or the answer scores 0."""


def _chain_xml(chain: Chain) -> str:
    labels = {index: link for link, index in chain.link_bodies().items()}
    return to_mjcf(chain, digits=4, labels=labels, wrap=False)


def render(item: Item) -> str:
    return TEMPLATE.format(scoring=SCORING, source=_chain_xml(item.source), target=_chain_xml(item.target))
