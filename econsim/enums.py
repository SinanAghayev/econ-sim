from enum import Enum, auto


class ConsumerType(Enum):
    """Who may buy a product."""

    GOVERNMENT = auto()
    REGULAR = auto()
    ALL = auto()

    @property
    def households_buy(self) -> bool:
        return self is not ConsumerType.GOVERNMENT

    @property
    def government_buys(self) -> bool:
        return self is not ConsumerType.REGULAR


class Job(Enum):
    OWNER = auto()  # Owns a firm and lives off its dividends
    PRIVATE = auto()  # Works for a firm
    GOVERNMENT = auto()  # Works for the government
    UNEMPLOYED = auto()  # No income (there are no benefits)


class AgeGroup(Enum):
    CHILD = auto()
    TEEN = auto()
    ADULT = auto()
    ELDER = auto()


class Gender(Enum):
    MALE = auto()
    FEMALE = auto()
