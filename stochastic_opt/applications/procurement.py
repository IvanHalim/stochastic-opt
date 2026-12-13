"""Two-stage procurement with limited emergency supply and paid unmet demand."""
from dataclasses import dataclass, astuple
import numpy as np
from ..risk import weighted_quantile
from ..scenario_program import solve_scenario_lp
from ..validation import array, probabilities


@dataclass(frozen=True)
class Procurement:
    """Costs per unit (salvage is a credit) and physical limits in demand units."""
    regular: float = 3.0
    emergency: float = 6.0
    penalty: float = 12.0
    salvage: float = 1.0
    order_cap: float = 140.0
    emergency_cap: float = 20.0

    def __post_init__(self):
        if not all(np.isfinite(v) and v >= 0 for v in astuple(self)):
            raise ValueError('costs and capacities must be finite and nonnegative')
        if not self.salvage <= self.regular <= self.emergency <= self.penalty:
            raise ValueError('require salvage <= regular <= emergency <= penalty')

    def _demand(self, demand):
        d = array(demand, 'scenario demand', 1)
        if np.any(d < 0):
            raise ValueError('demand must be nonnegative')
        return d

    def _dispatch(self, q, d):
        # Demand balance: q + expedited + unserved = d + surplus.
        expedited = np.clip(d - q, 0, self.emergency_cap)
        unserved = np.maximum(d - q - expedited, 0)
        surplus = np.maximum(q - d, 0)
        cost = self.regular*q + self.emergency*expedited + self.penalty*unserved - self.salvage*surplus
        residual = np.max(np.abs(q + expedited + unserved - d - surplus))
        return dict(cost=cost, expedited=expedited, unserved=unserved, surplus=surplus,
                    service_failure=unserved > 1e-8, balance_residual=float(residual))

    def recourse(self, order, demand):
        """Evaluate one frozen first-stage order on any new set of observations."""
        if np.ndim(order) != 0 or not np.isfinite(order) or not -1e-8 <= order <= self.order_cap+1e-8:
            raise ValueError('supply one scalar first-stage order within capacity')
        return self._dispatch(float(order), self._demand(demand))

    def perfect_information(self, demand):
        """Clairvoyant lower bound: a separate, advance order for each realized d."""
        d = self._demand(demand)
        return self._dispatch(np.minimum(d, self.order_cap), d)['cost']

    def solve(self, demand, weights=None, criterion='mean', alpha=.95,
              risk_aversion=1., service_epsilon=None):
        """Solve one shared order, optionally bounding P(unserved > 0) on training."""
        d = self._demand(demand)
        q_min = 0.0
        if service_epsilon is not None:
            if not 0 < service_epsilon < 1:
                raise ValueError('service_epsilon must lie in (0,1)')
            q_min = max(0., weighted_quantile(d, 1-service_epsilon, weights)-self.emergency_cap)
        rates = np.array([self.salvage, self.emergency, self.penalty])
        slopes = np.broadcast_to((self.regular-rates)[None, :, None], (len(d), 3, 1))
        intercepts = d[:, None]*rates
        intercepts[:, 2] -= (self.penalty-self.emergency)*self.emergency_cap
        result = solve_scenario_lp(slopes, intercepts, bounds=[(q_min, self.order_cap)],
                                   weights=weights, criterion=criterion, alpha=alpha, risk_aversion=risk_aversion)
        result['order'] = result['decision'][0]
        return result

    def references(self, demand, weights=None):
        """Value of stochastic solution and of perfect information on the same law."""
        d = self._demand(demand)
        p = probabilities(weights, len(d))
        ev_order = min(float(p @ d), self.order_cap)
        eev = float(p @ self.recourse(ev_order, d)['cost'])
        rp = self.solve(d, weights=p)
        ws = float(p @ self.perfect_information(d))
        return dict(expected_value_order=ev_order, stochastic_order=rp['order'],
                    expected_result_of_ev=eev, recourse_problem=rp['objective'],
                    wait_and_see=ws, vss=eev-rp['objective'], evpi=rp['objective']-ws)
