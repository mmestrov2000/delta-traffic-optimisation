# Delta Traffic Optimisation

This repository contains our solution for the traffic optimisation task from [Delta Competition 2026](https://delta-competition.com/). The competition combined three theoretical rounds with one larger practical optimisation problem. The theoretical rounds were:

- Graph Theory
- Queue Theory
- Latent Spaces and Neural Optimisation

Together, the theoretical rounds were worth 100 points. The main traffic optimisation problem was worth 200 points.

## Main Problem

The practical task models a simplified version of Zagreb's road network:

- `1717` intersections and `3535` directed road segments
- `341` signalised intersections
- `5215` simulated vehicle trips
- a `4` hour simulation window with temporary road closures

The goal was to define phase groupings, green times, and offsets for every traffic light so that the total delay across all vehicles is as small as possible.

The full specification is available in [problem_statement.pdf](problem_statement.pdf).

## Our Approach

We started by building intuition instead of immediately over-engineering the solution:

1. Visualise the map and simulate cars moving through the network.
2. Understand where queues actually form and how closures affect the routes.
3. Try very simple baselines first, including a single-phase setup.
4. Use those experiments to see whether more complex phase plans were actually buying us anything.

That exploration showed that we were already very close to the global minimum with a one-phase configuration and a `120` second green interval, which effectively means "always green" for each incoming direction group. From there, the biggest gains came from micro-optimising offsets rather than introducing significantly more complex phase logic.

In practice, our solution focused on:

- simulation-driven exploration
- comparing simple baselines before adding complexity
- offset tuning to squeeze out the best possible score

## Repository Overview

- [`src/`](src) contains the simulator, validator, routing, and visualisation utilities
- [`solver/`](solver) contains solver implementations and optimisation experiments
- [`scripts/`](scripts) contains helper scripts for analysis, optimisation, and submission workflows
- [`solutions/`](solutions) stores baseline and best-performing solutions
- [`data/`](data) contains the network, traffic lights, trips, coordinates, and closure inputs

## Thoughts on Real-World Use

The simulated task was useful for experimentation, but it is not a particularly realistic model of how city-wide traffic control should work in production.

A more scalable real-world approach would likely include:

- estimating expected traffic volume on each edge
- optimising phases at each intersection so they align with incoming traffic from neighbouring nodes
- optimising phase groupings to minimise conflicts while preserving throughput
- tuning offsets locally to create green waves along important corridors

The hardest real-world challenge is incident response. In practice, we do not know in advance which intersections or edges will be disrupted. A stronger system would therefore need a model that reacts to unexpected closures and outputs a near-optimal traffic-light configuration for the current network state. That points toward a machine learning system trained to map sets of closed edges and traffic conditions to a robust signal plan.

## Running the Simulator

Example commands:

```bash
python -m solver.baseline_uniform
python -m src.run_sim --solution solutions/baseline.txt
python -m src.run_sim --solution solutions/baseline.txt --viz
```
