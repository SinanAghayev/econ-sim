"""Temporary shocks for experiments.

supply:     production in one country costs SHOCK_STRENGTH times more for SHOCK_LENGTH days
            (think: an energy crisis or a broken supply chain).
confidence: everyone's save urge rises by SHOCK_STRENGTH for SHOCK_LENGTH days
            (think: a scare that makes people hold on to their money).
"""

import src.data_types.constants as constants
import src.data_types.data_collections as data_collections

_original_costs = {}


def reset():
    _original_costs.clear()
    constants.SAVE_URGE_SHOCK = 0.0


def apply(day):
    if constants.SHOCK is None:
        return
    active = constants.SHOCK_DAY <= day < constants.SHOCK_DAY + constants.SHOCK_LENGTH

    if constants.SHOCK == "supply":
        country = data_collections.all_countries[constants.SHOCK_COUNTRY]
        if active and not _original_costs:
            for service in country.country_services:
                _original_costs[service] = service.cost_of_new_supply
                service.cost_of_new_supply *= constants.SHOCK_STRENGTH
        elif not active and _original_costs:
            for service, cost in _original_costs.items():
                service.cost_of_new_supply = cost
            _original_costs.clear()

    elif constants.SHOCK == "confidence":
        constants.SAVE_URGE_SHOCK = constants.SHOCK_STRENGTH if active else 0.0
