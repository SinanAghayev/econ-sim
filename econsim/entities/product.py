from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from econsim.enums import AgeGroup, ConsumerType, Gender

if TYPE_CHECKING:
    from econsim.entities.service import Service


@dataclass(eq=False)
class Product:
    """A kind of good or service. Several firms may sell the same product,
    competing on price; some products have a single seller.

    Attributes:
        productivity: Units one worker produces per day (before firm/country
            differences). Determines how cheap the product is to make.
        age_affinity / gender_affinity: How much each group likes the product (0-1).
    """

    name: str
    consumer_type: ConsumerType
    productivity: float
    age_affinity: dict[AgeGroup, float] = field(repr=False)
    gender_affinity: dict[Gender, float] = field(repr=False)
    id: int = -1
    offers: list[Service] = field(default_factory=list, repr=False)
