using Distributed
using Test

n_workers = 4
addprocs(n_workers, exeflags=["--project", "--threads=1"])  # MAKE SURE THIS IS ONLY RUN ONCE PER JULIA SESSION!


@everywhere using Assignment4
@everywhere using Assignment4.Problem1
@everywhere f(x) = x*sin(x) + 0.5 * x^2 - sqrt(x)
x_min = 2
x_max = 8
y_min = 0
y_max = 100

_g(x) = -(2/3)*x^(3/2) + x^3 / 6 + sin(x) - x * cos(x)
g(x_min, x_max) = _g(x_max) - _g(x_min)

n_points = nworkers() * 100_000

actual_integral = g(x_min, x_max)
est_integral = monte_carlo_integration(f, x_min, x_max, y_min, y_max, n_points)
@test isapprox(actual_integral, est_integral; rtol=0.001)

rmprocs(workers())