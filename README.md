# Assignment 4

This assignment is dependent on completing Assignment 1 (Getting Started with Julia), making sure you have properly setup your working environment.

## Project Setup

To start with, open a terminal in the root directory and start Julia. Next, activate the root environment and `instantiate` the project:
```txt
(@v1.8) pkg> activate .
  Activating project at `D:\Development\MPAGS\profiling-and-optimisation`

(Assignment4) pkg> instantiate
```

Next of all, add the `scripts` folder as a folder to your workspace in VS Code (`File->Add Folder to Workspace...`). Switch to the `scripts` environment in VS Code and start your REPL. First, instantiate the environment (see above). If you get issues with `Assignment4` not being registered, remove the package with `] rm Assignment4` and then `dev` it again with `dev ..`. You can save the workspace with `File->Save Workspace As...` and put the workspace file inside the `.vscode` folder, so it does not get committed to the main repo.

## Problem 1

In this problem, you will write a function that performs a Monte-Carlo integration of an arbitrary 1D function. Image a function $f$ which maps a real number $x$ to another real number $y$, e.g:
$$y=f(x)$$
The function provided in `src/problem1.jl` called `monte_carlo_integration` will try to estimate the definite integral of an input function. The objective is to estimate the following:
$$I=\int_{x_\text{min}}^{x_\text{max}} f(x) dx$$
We also must provide some guidance of the `y` region extrema to inform the search region. A good choice would be choosing the extrema as:
$$y_\text{min}=\min_{x_\text{min}<=x<=x_\text{max}} {f(x)}$$
$$y_\text{max}=\max_{x_\text{min}<=x<=x_\text{max}} {f(x)}$$

In your implementation, make use of `Distributed.jl` with either `pmap` or `@distributed` to calculate the integral.

## Problem 2

While offloading computation to other worker nodes is one advantage of multiprocessing, we can also take advantage of the memory from other machines. 

If you are only using a single machine with multiple processes, you cannot get this benefit. The only benefit one can gain from using multiprocessing over multithreading on the same machine is to make sure the Garbage Collector does not stop all processes to clean up memory. The GC still gets activated, but it will only stop the processes it is activated on. This makes MP slightly faster than MT for code which puts a lot of pressure on the GC.

In this task, you will learn to make use of `DistributedArrays.jl` to store sections of an array across many processes, and write a specialised function to perform a 1D convolution. Code for the serial implementation is already given in `src/problem2.jl`, your task is to implement a version which takes in a `DArray` type instead.

### Tips:
1. Read the first part documentation for [`DistributedArrays.jl` docs](https://juliaparallel.org/DistributedArrays.jl/stable/). The functions that are useful are `localpart`, `localindices`.
2. Make use of the `SPMD` (single program multiple data) submodule in `DistributedArrays.jl`. A starting point is given below. You can write a function which just calculates the convolutions of the local parts of the array. You can access elements outside the local block  simply by indexing `xs`. `kernel` is copied to each worker.
3. Don't worry if the code is slower than the serial implementation, this will not be tested. You could use an implementation very similar to the one provided.
4. Feel free to use `println` statements within the SPMD function to make sense of what is happening. Use the `scripts/conv.jl` to test the function, making the problem size small enough to reason about.

## SPMD Example

```julia
using DistributedArrays.SPMD
function conv_1d_spmd!(ys, xs, kernel)
  x_local = localpart(xs)
  y_local = localpart(ys)
  fill!(y_local, zero(eltype(ys)))
  # ... etc
  return nothing
end
function conv_1d(xs::DArray, kernel::AbstractVector)
    ys = similar(xs)
    spmd(conv_1d_spmd!, ys, xs, kernel, pids=procs(xs))
    return ys
end
```
