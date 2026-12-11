# Barnes–Hut Particle Simulator

A C++ N-body simulator with a Python GUI for configuring galaxies, running simulations, and viewing particle snapshots.

Requires Linux or WSL, Python 3.10+, and a C++20 compiler with OpenMP support. The GUI also needs a graphical session and the native Qt/OpenGL libraries.

From the project root, create and activate a Python environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r visualization/requirements.txt
```

Compile the simulator on the machine where you will run it:

```bash
g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra \
    src/main.cpp src/octree.cpp src/physics.cpp -o simulation_release
```

Launch the application:

```bash
python visualization/app.py
```

1. In **Setup & Preview**, configure the particle distribution and motion. Use **Add** or **Duplicate** for multiple galaxies, and optionally enable a dark-matter halo under **Structure**.
2. Under **Run settings**, choose the timestep, integration steps, saved frames, and threads. In **Simulation**, choose the integrator, run name, and output folder.
3. Return to **Setup & Preview**, click **Generate preview**, then **Run simulation**. Progress and logs appear in **Simulation**.
4. When finished, go to **Saved Runs**, select the run, and click **Open selected run** for playback.

Drag the plot to rotate, Ctrl+drag or middle-drag to pan, and scroll to zoom. The plot controls provide playback speed, particle styling, and a projected-density histogram. Halo runs also have a **Stars / Dark matter / Both** selector.

Runs are saved under `output/` by default. For more details, see [visualization/README.md](visualization/README.md).
