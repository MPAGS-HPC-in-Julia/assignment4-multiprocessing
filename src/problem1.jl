module Problem1
using Distributed
using Random
"""
    monte_carlo_integration(f, x_min, x_max, y_min, y_max)

Performs an estimate of the integral of an arbitrary function f
in a specified region via Monte Carlo methods.

Uses `x_min`, `x_max`, `y_min`, and `y_max` to define a regular region in
which to sample points.

`f` is a function which takes in a single real value and produces a single real value.

`n` is the number of points to use in the sample.
"""
function monte_carlo_integration(f::Function, x_min::Real, x_max::Real, y_min::Real, y_max::Real, n::Int)
    # TODO: provide an implementation that uses the Distributed.jl library functions
    # You can assume that the 'monte_carlo_integration' and 'f' functions are available on all workers.
    return nothing
end


export monte_carlo_integration
end