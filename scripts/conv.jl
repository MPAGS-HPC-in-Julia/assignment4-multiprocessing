using Distributed
using Test
using Plots
using Random

n_workers = 4
addprocs(n_workers, exeflags=["--project", "--threads=1"]) # MAKE SURE THIS IS ONLY RUN ONCE PER JULIA SESSION!

@everywhere using Assignment4
@everywhere using Assignment4.Problem2
@everywhere using DistributedArrays

n = 1000
walk = cumsum(randn(n).*20)
sigma = 10
half_width = sigma*4
kernel = [exp(-(x/sigma)^2) for x in -half_width:1:half_width]
kernel ./= sum(kernel) # normalise
smoothed_walk = conv_1d(walk, kernel);
d_walk = distribute(walk)

d_smoothed_walk = conv_1d(d_walk, kernel);
copied_d_smoothed_walk = Array(d_smoothed_walk)
@test isapprox(copied_d_smoothed_walk, smoothed_walk)

using Plots
begin
    plt = plot(walk, label="Original", alpha=0.3)
    plot!(plt, smoothed_walk; linestyle=:dash, label="Smoothed", alpha=0.7, lw=2)
    plot!(plt, copied_d_smoothed_walk; linestyle=:dashdot, label="D Smoothed", alpha=0.7, lw=2)
    xlabel!(plt, "t")
    ylabel!(plt, "x")
    return plt
end

rmprocs(workers())