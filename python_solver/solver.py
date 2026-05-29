from typing import Type
import time

import numpy as np
import xarray as xr

from stepper import Stepper, LFStepper


class ShallowWaterSolver:
    def __init__(self, nx: int, ny: int, stepper_cls: Type[Stepper] = LFStepper):
        self.Lx: float = 1.0
        self.Ly: float = 1.0
        self.nx: int = nx
        self.ny: int = ny
        self.dx: float = self.Lx / nx
        self.dy: float = self.Ly / ny
        self.shape: tuple[int, int, int] = (3, nx, ny)
        self.stepper: Stepper = stepper_cls()

        self.g = 9.81
        self.bc = "periodic"

        # Cell centre coordinates, excluding ghost cells
        self.x = np.linspace(self.dx / 2, self.Lx - self.dx / 2, num=nx)
        self.y = np.linspace(self.dy / 2, self.Ly - self.dy / 2, num=ny)
        # nx=3:
        #   -----+--------+--------+-----
        #   0   .16      .5       .83   1

        # State conserved variables: shape (3, nx+2, ny+2), including ghost cells
        #     U[0][,] = [ h  ][,] =  h[nx+2][ny+2] = water height
        # U = U[1][,] = [ hu ][,] = hu[nx+2][ny+2] = x-momentum
        #     U[2][,] = [ hv ][,] = hv[nx+2][ny+2] = y-momentum
        self.U = np.zeros(shape=(3, nx + 2, ny + 2))

    # -------------------------------------------------------------------------
    # Initial conditions
    # -------------------------------------------------------------------------

    def set_initial_condition(self, h0: np.ndarray, u0: np.ndarray, v0: np.ndarray):
        assert (
            h0.shape == self.shape[1:]
        ), f"h0 must have shape (nx,ny)={self.shape[1:]}, got {h0.shape}"  # (nx, ny)
        assert (
            u0.shape == self.shape[1:]
        ), f"u0 must have shape (nx,ny)={self.shape[1:]}, got {u0.shape}"  # (nx, ny)
        assert (
            v0.shape == self.shape[1:]
        ), f"v0 must have shape (nx,ny)={self.shape[1:]}, got {v0.shape}"  # (nx, ny)
        self.U[0, 1:-1, 1:-1] = h0  # interior cells <- h0
        self.U[1, 1:-1, 1:-1] = h0 * u0  # interior cells <- h0 * u0
        self.U[2, 1:-1, 1:-1] = h0 * v0  # interior cells <- h0 * v0

    def set_initial_condition_dam(
        self,
        xdam: float = None,
        ydam: float = None,
        low: float = 1.0,
        high: float = 2.0,
    ):
        xdam = xdam or self.Lx / 2
        ydam = ydam or self.Ly / 2
        low = low or 1.0
        high = high or 2.0

        xx, yy = np.meshgrid(self.x, self.y, indexing="ij")
        h0 = np.where((xx < xdam) & (yy < ydam), high, low)
        u0 = np.zeros_like(h0)
        v0 = np.zeros_like(h0)
        self.set_initial_condition(h0, u0, v0)

    # -------------------------------------------------------------------------
    # Stability
    # -------------------------------------------------------------------------

    def max_wave_speed(self) -> float:
        h = self.U[0, :, :]
        h_safe = np.where(h > 0.0, h, 0.0)
        g = 9.81
        return np.max(np.sqrt(g * h_safe))

    def cfl_number(self, dt: float) -> float:
        s_max = self.max_wave_speed()
        return s_max * dt * (1 / self.dx + 1 / self.dy)

    # -------------------------------------------------------------------------
    # Main loop
    # -------------------------------------------------------------------------

    def run(
        self,
        t_end: float,
        dt: float,
        output_interval: float = 0.1,
        netcdf_path: str = "swe_output.nc",
        verbose: bool = True,
    ) -> xr.Dataset:

        t = 0
        step_idx = 0
        next_output = 0.0

        # storage for snapshots
        snap_h: list[np.ndarray] = []
        snap_u: list[np.ndarray] = []
        snap_v: list[np.ndarray] = []
        snap_t: list[float] = []

        counter_start = time.perf_counter()

        scheme: str = type(self.stepper).__name__
        print(f"[SWE Solver] scheme={scheme}  nx={self.nx}  ny={self.ny}")
        # print(f"             bc={self.bc}")
        print(f"             t_end={t_end}  dt={dt}")
        print(f"             output every {output_interval} s  →  {netcdf_path}")
        print("-" * 60)

        while t <= t_end + 1e-12:

            # ---- snapshot ----
            if t >= next_output - 1e-12:
                h_int = self.U[0, 1:-1, 1:-1].copy()
                hu_int = self.U[1, 1:-1, 1:-1]
                hv_int = self.U[2, 1:-1, 1:-1]

                h_safe = np.where(h_int > 0.0, h_int, 1.0)
                u_int = np.where(h_int > 0.0, hu_int / h_safe, 0.0)
                v_int = np.where(h_int > 0.0, hv_int / h_safe, 0.0)

                snap_h.append(h_int)
                snap_u.append(u_int)
                snap_v.append(v_int)
                snap_t.append(t)

                cfl = self.cfl_number(dt)
                if verbose:
                    h_min = h_int.min()
                    h_max = h_int.max()
                    print(
                        f"  t={t:.4f} s  step={step_idx:6d}  "
                        f"h=[{h_min:.4f}, {h_max:.4f}]  CFL={cfl:.3f}"
                    )
                next_output += output_interval

            # ---- time step ----
            self.U = self.stepper.step(self.U, self.dx, self.dy, dt)
            t += dt
            step_idx += 1

        counter_elapsed = time.perf_counter() - counter_start
        if verbose:
            print("-" * 60)
            print(
                f"[SWE Solver] Done. {step_idx} steps in {counter_elapsed:.2f} s "
                f"({step_idx / counter_elapsed:.0f} steps/s)"
            )
            print(f"             {len(snap_t)} snapshots saved.")

        # ---- build xarray Dataset ----
        ds: xr.Dataset = self._build_dataset(snap_t, snap_h, snap_u, snap_v)

        # ---- write NetCDF ----
        ds.to_netcdf(netcdf_path)
        if verbose:
            print(f"[SWE Solver] NetCDF written → {netcdf_path}")

        return ds

    # ------------------------------------------------------------------
    # xarray / NetCDF helpers
    # ------------------------------------------------------------------

    def _build_dataset(
        self,
        times: list[float],
        snap_h: list[np.ndarray],
        snap_u: list[np.ndarray],
        snap_v: list[np.ndarray],
    ) -> xr.Dataset:
        """
        Pack simulation snapshots into an :class:`xarray.Dataset`.

        Dimensions
        ----------
        time : physical simulation time (s)
        x    : cell-centre x-coordinate (m)
        y    : cell-centre y-coordinate (m)

        Variables
        ---------
        h    : water depth (m)
        u    : x-velocity (m s⁻¹)
        v    : y-velocity (m s⁻¹)
        spd  : flow speed = sqrt(u²+v²) (m s⁻¹)
        """
        time_arr = np.array(times, dtype=np.float64)
        h_arr = np.stack(snap_h, axis=0)  # (n_snaps, nx, ny)
        u_arr = np.stack(snap_u, axis=0)
        v_arr = np.stack(snap_v, axis=0)
        spd_arr = np.sqrt(u_arr**2 + v_arr**2)

        scheme_name = type(self.stepper).__name__

        ds = xr.Dataset(
            {
                "h": xr.DataArray(
                    h_arr,
                    dims=["time", "x", "y"],
                    attrs={"long_name": "Water depth", "units": "m"},
                ),
                "u": xr.DataArray(
                    u_arr,
                    dims=["time", "x", "y"],
                    attrs={"long_name": "x-velocity", "units": "m s-1"},
                ),
                "v": xr.DataArray(
                    v_arr,
                    dims=["time", "x", "y"],
                    attrs={"long_name": "y-velocity", "units": "m s-1"},
                ),
                "spd": xr.DataArray(
                    spd_arr,
                    dims=["time", "x", "y"],
                    attrs={"long_name": "Flow speed", "units": "m s-1"},
                ),
            },
            coords={
                "time": xr.DataArray(
                    time_arr,
                    dims=["time"],
                    attrs={"long_name": "Simulation time", "units": "s"},
                ),
                "x": xr.DataArray(
                    self.x,
                    dims=["x"],
                    attrs={"long_name": "x coordinate (cell centre)", "units": "m"},
                ),
                "y": xr.DataArray(
                    self.y,
                    dims=["y"],
                    attrs={"long_name": "y coordinate (cell centre)", "units": "m"},
                ),
            },
            attrs={
                "title": "2-D Shallow Water Equations simulation",
                "scheme": scheme_name,
                "nx": self.nx,
                "ny": self.ny,
                "Lx": self.Lx,
                "Ly": self.Ly,
                "dx": self.dx,
                "dy": self.dy,
                "g": self.g,
                "bc": self.bc,
                "Conventions": "CF-1.8",
            },
        )
        return ds


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run a 2-D SWE simulation.")
    parser.add_argument(
        "--scheme",
        choices=["euler", "lax"],
        default="lax",
        help="Time-stepping scheme (default: lax)",
    )
    parser.add_argument(
        "--ic",
        choices=["dam_break", "gaussian"],
        default="dam_break",
        help="Initial condition preset (default: dam_break)",
    )
    parser.add_argument("--nx", type=int, default=100, help="Grid cells in x")
    parser.add_argument("--ny", type=int, default=100, help="Grid cells in y")
    parser.add_argument("--t_end", type=float, default=0.3, help="End time (s)")
    parser.add_argument("--dt", type=float, default=5e-4, help="Time step (s)")
    parser.add_argument(
        "--output_interval", type=float, default=0.05, help="Snapshot interval (s)"
    )
    parser.add_argument("--output", default="swe_output.nc", help="NetCDF output path")
    parser.add_argument(
        "--bc", choices=["periodic", "zero_gradient"], default="zero_gradient"
    )
    args = parser.parse_args()

    # stepper_cls = LFStepper if args.scheme == "lax" else ForwardEuler
    stepper_cls = LFStepper

    solver = ShallowWaterSolver(
        nx=args.nx,
        ny=args.ny,
        # Lx=1.0,
        # Ly=1.0,
        # g=9.81,
        # stepper_cls=stepper_cls,
        # bc=args.bc,
    )

    if args.ic == "dam_break":
        solver.set_initial_condition_dam(high=2.0, low=1.0)
    else:
        solver.set_initial_conditions_gaussian(
            h_background=1.0, amplitude=0.5, sigma=0.07
        )

    ds = solver.run(
        t_end=args.t_end,
        dt=args.dt,
        output_interval=args.output_interval,
        netcdf_path=args.output,
        verbose=True,
    )

    print(ds)
