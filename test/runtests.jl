using Distributed
using Test
using Random
Random.seed!(1234)


n_workers = 4
addprocs(n_workers, exeflags=["--project", "--threads=1"])

@everywhere using Assignment4
@everywhere using Assignment4.Problem1
@everywhere using Assignment4.Problem2
@everywhere using DistributedArrays
@everywhere f(x) = x*sin(x) + 0.5 * x^2 - sqrt(x)
_g(x) = -(2/3)*x^(3/2) + x^3 / 6 + sin(x) - x * cos(x)
g(x_min, x_max) = _g(x_max) - _g(x_min)


@testset "Problem 1 - Test 1" begin
    x_min = 2
    x_max = 8
    y_min = 0
    y_max = 100
    
    
    
    n_points = nworkers() * 100_000
    
    actual_integral = g(x_min, x_max)
    est_integral = monte_carlo_integration(f, x_min, x_max, y_min, y_max, n_points)
    @test isapprox(actual_integral, est_integral; rtol=0.01)
end

@testset "Problem 1 - Test 2" begin
    x_min = 2
    x_max = 8
    y_min = 0
    y_max = 10
    
    
    
    n_points = nworkers() * 100_000
    
    actual_integral = 18.5314
    @everywhere sqrt_f(x) = sqrt(f(x))
    est_integral = monte_carlo_integration(sqrt_f, x_min, x_max, y_min, y_max, n_points)
    @test isapprox(actual_integral, est_integral; rtol=0.1)
end

@testset "Problem 2" begin
    n = 1000
    walk = cumsum(randn(n).*20)
    sigma = 10
    half_width = sigma*4
    kernel = [exp(-(x/sigma)^2) for x in -half_width:1:half_width]
    kernel ./= sum(kernel) # normalise
    smoothed_walk = conv_1d(walk, kernel);
    d_walk = dzeros(eltype(walk), size(walk)...)
    d_walk .= walk

    d_smoothed_walk = conv_1d(d_walk, kernel);
    copied_d_smoothed_walk = Array(d_smoothed_walk)
    @test isapprox(copied_d_smoothed_walk, smoothed_walk)
end

rmprocs(workers())