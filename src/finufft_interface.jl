using FINUFFT

const FIN_EPS = 1f-6

"""
    finufft_nodes(traj)

Convert trajectory from cycles/FOV for NFFT.jl / our NDFT implementation
to FINUFFT's radians convention.
"""
function finufft_nodes(traj::AbstractMatrix{<:Real})
    xj = Float32.(2f0 * π .* vec(traj[1, :]))
    yj = Float32.(2f0 * π .* vec(traj[2, :]))
    return xj, yj
end

"""
    make_finufft2d_cpu_plans(ksp_traj, Nx, Ny, Z; eps=1f-6)

Create one type-2 forward plan and one type-1 adjoint plan per shot.

Forward:
    Y_s = A_s * X
    type 2, iflag = -1

Adjoint:
    X_s = A_s' * Y_s
    type 1, iflag = +1

The `Z` dimension is handled as FINUFFT's `ntrans`, i.e. many
right-hand sides with the same nonuniform point set.
"""
function make_finufft2d_cpu_plans(ksp_traj, Nx::Int, Ny::Int, Z::Int; eps=1f-6)
    fplans = Vector{Any}(undef, length(ksp_traj))
    aplans = Vector{Any}(undef, length(ksp_traj))

    for s in eachindex(ksp_traj)
        xj, yj = finufft_nodes(ksp_traj[s])

        # Type 2: uniform modes -> nonuniform samples.
        pf = FINUFFT.finufft_makeplan(
            2, [Nx, Ny], -1, Z, eps;
            dtype=Float32,
            modeord=0,
        )
        FINUFFT.finufft_setpts!(pf, xj, yj)

        # Type 1: nonuniform samples -> uniform modes.
        pa = FINUFFT.finufft_makeplan(
            1, [Nx, Ny], +1, Z, eps;
            dtype=Float32,
            modeord=0,
        )
        FINUFFT.finufft_setpts!(pa, xj, yj)

        fplans[s] = pf
        aplans[s] = pa
    end

    return fplans, aplans
end

function destroy_finufft_plans!(plans)
    for p in plans
        FINUFFT.finufft_destroy!(p)
    end
    return nothing
end

function finufft_adjoint_cpu!(i_out, i_buf, aplans, ksp_data_shots)
    fill!(i_out, 0)

    for s in eachindex(aplans)
        # type 1: input J×Z, output Nx×Ny×Z
        FINUFFT.finufft_exec!(aplans[s], ksp_data_shots[s], i_buf)
        i_out .+= i_buf
    end

    return i_out
end

function finufft_forward_cpu!(k_out_shots, fplans, img)
    for s in eachindex(fplans)
        # type 2: input Nx×Ny×Z, output J×Z
        FINUFFT.finufft_exec!(fplans[s], img, k_out_shots[s])
    end

    return k_out_shots
end

function make_finufft2d_gpu_plans(ksp_traj, Nx::Int, Ny::Int, Z::Int; eps=1f-6)
    fplans = Vector{Any}(undef, length(ksp_traj))
    aplans = Vector{Any}(undef, length(ksp_traj))

    for s in eachindex(ksp_traj)
        xj, yj = finufft_nodes(ksp_traj[s])
        xj_d = cu(xj)
        yj_d = cu(yj)

        # Type 2: uniform modes -> nonuniform samples.
        pf = FINUFFT.cufinufft_makeplan(
            2, [Nx, Ny], -1, Z, eps;
            dtype=Float32,
            modeord=0,
        )
        FINUFFT.cufinufft_setpts!(pf, xj_d, yj_d)

        # Type 1: nonuniform samples -> uniform modes.
        pa = FINUFFT.cufinufft_makeplan(
            1, [Nx, Ny], +1, Z, eps;
            dtype=Float32,
            modeord=0,
        )
        FINUFFT.cufinufft_setpts!(pa, xj_d, yj_d)

        fplans[s] = pf
        aplans[s] = pa
    end

    return fplans, aplans
end

function destroy_cufinufft_plans!(plans)
    for p in plans
        FINUFFT.cufinufft_destroy!(p)
    end
    return nothing
end

function finufft_adjoint_gpu!(i_out_gpu, i_buf_gpu, aplans_gpu, ksp_data_gpu_shots)
    fill!(i_out_gpu, 0)

    for s in eachindex(aplans_gpu)
        # type 1: input J×Z, output Nx×Ny×Z
        FINUFFT.cufinufft_exec!(aplans_gpu[s], ksp_data_gpu_shots[s], i_buf_gpu)
        i_out_gpu .+= i_buf_gpu
    end

    CUDA.synchronize()
    return i_out_gpu
end

function finufft_forward_gpu!(k_out_gpu_shots, fplans_gpu, img_gpu)
    for s in eachindex(fplans_gpu)
        # type 2: input Nx×Ny×Z, output J×Z
        FINUFFT.cufinufft_exec!(fplans_gpu[s], img_gpu, k_out_gpu_shots[s])
    end

    CUDA.synchronize()
    return k_out_gpu_shots
end