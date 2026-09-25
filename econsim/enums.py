from enum import Enum, auto


class ServiceConsumerType(Enum):
    """Who is allowed to buy a service."""

    GOVERNMENT = auto()
    REGULAR = auto()
    ALL = auto()


class AgeGroup(Enum):
    CHILD = auto()
    TEEN = auto()
    ADULT = auto()
    ELDER = auto()

    @property
    def balance_multiplier(self) -> float:
        return _BALANCE_MULTIPLIER[self]


_BALANCE_MULTIPLIER = {
    AgeGroup.CHILD: 0.5,
    AgeGroup.TEEN: 0.8,
    AgeGroup.ADULT: 2.0,
    AgeGroup.ELDER: 3.0,
}


class Gender(Enum):
    MALE = auto()
    FEMALE = auto()
