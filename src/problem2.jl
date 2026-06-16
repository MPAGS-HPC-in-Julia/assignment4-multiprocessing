module Problem2
using Distributed
using DistributedArrays
using DistributedArrays.SPMD
"""
    conv_1d(xs, kernel)

Takes in a 1D vector of points (`xs`) and convolves with a supplied kernel (`kernel`).

Function pads the input vector with zeros on either side.

Return a new vector, `similar` to `xs` with the resulting convolution.
"""
function conv_1d(xs::AbstractVector, kernel::AbstractVector)
    ys = similar(xs)
    # Reset to zero
    fill!(ys, zero(eltype(ys)))
    w = length(kernel)
    half_w = fld(w, 2)
    kernel_indices = CartesianIndex(-half_w):CartesianIndex(half_w)
    n = length(xs)
    @inbounds for i in CartesianIndices(xs)
        for (j, k) in enumerate(kernel_indices)
            kernel_el = kernel[j]
            el_i = k+i
            el = if CartesianIndex(1)<=el_i<=CartesianIndex(n)
                xs[el_i]
            else
                zero(eltype(xs))
            end

            ys[i] += el * kernel_el
        end
    end
    return ys
end

function conv_1d_spmd!(ys, xs, kernel)
    # this function runs locally on each worker - SPMD
    x_local = localpart(xs)
    y_local = localpart(ys)

    fill!(y_local, zero(eltype(y_local)))
    # TODO: COMPLETE THE IMPLEMENTATION HERE
    return nothing
end
function conv_1d(xs::DArray, kernel::AbstractVector)
    ys = similar(xs)
    spmd(conv_1d_spmd!, ys, xs, kernel, pids=workers())
    return ys
end

export conv_1d

end