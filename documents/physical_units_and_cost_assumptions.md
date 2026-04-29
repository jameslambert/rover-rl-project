# Physical Units and Cost Assumptions

The physical Q-learning configs reinterpret the environment as a lunar volatile/resource extraction task with rewards in USD.

## Units

- Distance and position: meters (`m`)
- Battery: kilowatt-hours (`kWh`)
- Carried mass: kilograms (`kg`)
- Carried resource value: USD
- Resource field: recoverable product yield, `kg product / kg drilled material`
- Reward: USD profit or cost

## Baseline Physical Scale

- Rover scale is based on NASA VIPER-like lunar prospecting: roughly 450 kg rover mass, 20 km planned traverse, solar-charged battery, and lunar south-pole volatile prospecting context.
- Battery capacity is set to `5.42 kWh`, from a NASA VIPER technical briefing that lists `5420 W-hr`.
- Movement step is `50 m`, representing a coarse high-level traverse decision rather than wheel-level control.
- The simulated field is `1000 m x 1000 m`; the depot radius is `100 m`.
- Depot-zone drilling is disabled in the physical configs, so the depot is only a processing and return site.

## Economic Parameters

- `resource_value_per_kg = 7000 USD/kg`: lower-bound space replacement value based on SpaceX rideshare pricing of about `$7,000/kg` to SSO. This is conservative for lunar-surface material because delivery to the lunar surface is more expensive than reaching LEO/SSO.
- `energy_cost_per_kwh = 0.1207 USD/kWh`: Colorado 2024 average retail electricity price from the U.S. Energy Information Administration, used as a terrestrial proxy for valuing rover energy.
- `mobility_wear_cost_per_m = 0.50 USD/m`: nominal traverse wear and operations charge. This is intentionally much lower than amortizing the full VIPER science mission cost, because the MDP is modeling repeated production-style extraction rather than one-off science-mission accounting.
- `drill_wear_cost_per_kg = 25 USD/kg`: nominal drill/tool wear cost for excavated material.
- `deposit_handling_cost = 100 USD`: fixed depot handling/processing cost per successful deposit.
- `failed_action_cost = 50 USD`: fixed penalty for invalid actions such as attempting to deposit away from the depot.
- `battery_empty_cost = 5000 USD`: terminal penalty for exhausting battery reserves.
- `time_step_cost = 5 USD`: small operations cost per decision step.

## Source Anchors

- NASA VIPER pages describe the rover as a lunar south-pole volatile prospecting rover with a 100-day mission, 20 km distance goal, about 450 kg rover mass, solar-charged battery, and 450 W peak power.
- A NASA VIPER technical briefing lists beginning-of-life battery capacity as `5420 W-hr`.
- NASA TRIDENT material describes the drill as a 1-meter rotary-percussive drill; NASA NTRS material lists rotary and percussive actuators of `200 W` each.
- NASA CLPS material frames commercial lunar delivery services; NASA's 2025 Blue Origin VIPER delivery task order has a potential value of `$190 million`, which provides upper-bound context for how expensive lunar-surface logistics can be.
- EIA 2024 state electricity profiles list Colorado average retail electricity price as `12.07 cents/kWh`.
- SpaceX rideshare public pricing is commonly reported as `350,000 USD` for up to `50 kg`, with additional mass at `7,000 USD/kg` in 2026.
