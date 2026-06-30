module DirectNDFT2DBench

using LinearAlgebra

export centered_coords, ndft_matrix, ndft_matrices_cpu, ndft_matrices_gpu,
       as_rhs, as_volume,
       forward_cpu!, forward_cpu, adjoint_cpu!, adjoint_cpu,
       forward_gpu!, forward_gpu, adjoint_gpu!, adjoint_gpu

"""Integer-centred DFT coordinates: even N => -N/2:N/2-1, odd N => -(N-1)/2:(N-1)/2."""
centered_coords(N::Integer) = iseven(N) ? collect(-(N ÷ 2):(N ÷ 2 - 1)) : collect(-((N - 1) ÷ 2):((N - 1) ÷ 2))

function _phase_table(k::AbstractVector, coords::AbstractVector{<:Integer}, ::Type{T}) where {T<:Complex}
    P = Matrix{T}(undef, length(k), length(coords))
    @inbounds for j in eachindex(k)
        kj = float(k[j])
        step = T(cis(-2π * kj))
        val  = T(cis(-2π * kj * coords[1]))
        P[j, 1] = val
        for n in 2:length(coords)
            val *= step
            P[j, n] = val
        end
    end
    return P
end

"""
    ndft_matrix(kx, ky, Nx, Ny; T=ComplexF32)

Build dense 2D NDFT matrix `A` of size `(J, Nx*Ny)` for sample locations
`(kx, ky)`. It acts on `vec(img)` with column-major image order.
Coordinates are integer-centred; k-space coordinates are cycles/pixel i.e. (-0.5, 0.5).
"""
function ndft_matrix(kx::AbstractVector, ky::AbstractVector, Nx::Integer, Ny::Integer; T::Type{<:Complex}=ComplexF32)
    length(kx) == length(ky) || throw(DimensionMismatch("kx and ky must have equal length"))
    xcoords, ycoords = centered_coords(Nx), centered_coords(Ny)
    Px = _phase_table(kx, xcoords, T)          # J × Nx
    Py = _phase_table(ky, ycoords, T)          # J × Ny
    A = Matrix{T}(undef, length(kx), Nx * Ny)  # J × M
    @inbounds for y in 1:Ny
        base = (y - 1) * Nx
        py = @view Py[:, y]
        for x in 1:Nx
            @views A[:, base + x] .= Px[:, x] .* py
        end
    end
    return A
end

"""CPU precompute: `kxs[s]`, `kys[s]` are shot-wise trajectory vectors."""
ndft_matrices_cpu(kxs, kys, Nx::Integer, Ny::Integer; T::Type{<:Complex}=ComplexF32) =
    [ndft_matrix(kxs[s], kys[s], Nx, Ny; T=T) for s in eachindex(kxs, kys)]

"""GPU precompute. Requires `using CUDA` before calling. Returns `Vector{CuMatrix}`."""
ndft_matrices_gpu(kxs, kys, Nx::Integer, Ny::Integer; T::Type{<:Complex}=ComplexF32) =
    [CUDA.cu(A) for A in ndft_matrices_cpu(kxs, kys, Nx, Ny; T=T)]

"""View/reshape an `(Nx,Ny,R)` volume as an `(Nx*Ny,R)` RHS matrix."""
as_rhs(img::AbstractArray{<:Complex,3}) = reshape(img, size(img,1) * size(img,2), size(img,3))

"""Reshape an `(Nx*Ny,R)` RHS matrix back to `(Nx,Ny,R)`."""
as_volume(X::AbstractMatrix, Nx::Integer, Ny::Integer) = reshape(X, Nx, Ny, size(X,2))

function _check_forward(As, X)
    isempty(As) && throw(ArgumentError("As is empty"))
    M, R = size(X)
    all(size(A,2) == M for A in As) || throw(DimensionMismatch("all A matrices need size(A,2) == size(X,1)"))
    return R
end

function _check_adjoint(As, Ys)
    length(As) == length(Ys) || throw(DimensionMismatch("As and Ys must have equal shot count"))
    isempty(As) && throw(ArgumentError("As is empty"))
    R = size(Ys[1], 2)
    all(size(As[s],1) == size(Ys[s],1) && size(Ys[s],2) == R for s in eachindex(As)) ||
        throw(DimensionMismatch("each Ys[s] must have size (size(As[s],1), R)"))
    return size(As[1],2), R
end

"""CPU forward: `Ys[s] = As[s] * X`, with `X` an `(M,R)` matrix."""
function forward_cpu!(Ys::AbstractVector, As::AbstractVector, X::AbstractMatrix)
    length(Ys) == length(As) || throw(DimensionMismatch("Ys and As must have equal shot count"))
    R = _check_forward(As, X)
    for s in eachindex(As)
        size(Ys[s]) == (size(As[s],1), R) || throw(DimensionMismatch("Ys[$s] has wrong size"))
        mul!(Ys[s], As[s], X)
    end
    return Ys
end

function forward_cpu(As::AbstractVector, X::AbstractMatrix)
    _check_forward(As, X)
    T = promote_type(eltype(As[1]), eltype(X))
    Ys = [Matrix{T}(undef, size(A,1), size(X,2)) for A in As]
    return forward_cpu!(Ys, As, X)
end

"""CPU adjoint accumulation: `Xsum = sum_s As[s]' * Ys[s]`."""
function adjoint_cpu!(Xsum::AbstractMatrix, As::AbstractVector, Ys::AbstractVector)
    M, R = _check_adjoint(As, Ys)
    size(Xsum) == (M, R) || throw(DimensionMismatch("Xsum has wrong size"))
    fill!(Xsum, zero(eltype(Xsum)))
    α = one(eltype(Xsum)); β = one(eltype(Xsum))
    for s in eachindex(As)
        mul!(Xsum, adjoint(As[s]), Ys[s], α, β)
    end
    return Xsum
end

function adjoint_cpu(As::AbstractVector, Ys::AbstractVector)
    M, R = _check_adjoint(As, Ys)
    T = promote_type(eltype(As[1]), eltype(Ys[1]))
    return adjoint_cpu!(Matrix{T}(undef, M, R), As, Ys)
end

"""GPU forward.`As_gpu` and `X_gpu` should already live on the GPU."""
function forward_gpu!(Ys_gpu::AbstractVector, As_gpu::AbstractVector, X_gpu::AbstractMatrix; sync::Bool=true)
    forward_cpu!(Ys_gpu, As_gpu, X_gpu)
    sync && CUDA.synchronize()
    return Ys_gpu
end

function forward_gpu(As_gpu::AbstractVector, X_gpu::AbstractMatrix; sync::Bool=true)
    _check_forward(As_gpu, X_gpu)
    T = promote_type(eltype(As_gpu[1]), eltype(X_gpu))
    Ys_gpu = [similar(X_gpu, T, size(A,1), size(X_gpu,2)) for A in As_gpu]
    return forward_gpu!(Ys_gpu, As_gpu, X_gpu; sync=sync)
end

"""GPU adjoint accumulation. Returns GPU matrix`."""
function adjoint_gpu!(Xsum_gpu::AbstractMatrix, As_gpu::AbstractVector, Ys_gpu::AbstractVector; sync::Bool=true)
    adjoint_cpu!(Xsum_gpu, As_gpu, Ys_gpu)
    sync && CUDA.synchronize()
    return Xsum_gpu
end

function adjoint_gpu(As_gpu::AbstractVector, Ys_gpu::AbstractVector; sync::Bool=true)
    M, R = _check_adjoint(As_gpu, Ys_gpu)
    T = promote_type(eltype(As_gpu[1]), eltype(Ys_gpu[1]))
    Xsum_gpu = similar(Ys_gpu[1], T, M, R)
    return adjoint_gpu!(Xsum_gpu, As_gpu, Ys_gpu; sync=sync)
end

end # module
