using NFFT, BenchmarkTools, LinearAlgebra, CUDA, JLD2

include("../src/direct_ndft2d.jl")
using .DirectNDFT2DBench

include("../src/finufft_interface.jl")

# -------------------------
# Parameter grid
# -------------------------

shots_list = [25, 50, 100, 200] # number of shots 
J_list     = [400] # number of phase encodes
#J_list     = [1000] # number of phase encodes
#J_list     = [20, 100] # number of phase encodes
Z_list     = [60, 100, 128, 160, 200] # image dimensions
#Z_list     = [128] # image dimensions
#Z_list     = [60, 160] # image dimensions

out_fname = "output/all_ndft_nufft_finufft_benchmarks.jld2"

if isfile(out_fname)
    result_file = JLD2.load(out_fname)
    result_dict = haskey(result_file, "result_dict") ? result_file["result_dict"] : result_file
else
    result_dict = Dict{String,Any}()
end

# Optional switches while debugging
RUN_NFFT_CPU   = true
RUN_NDFT_CPU   = true
RUN_NDFT_GPU   = true
RUN_FINUFFT_CPU = true
RUN_FINUFFT_GPU = true

# -------------------------
# Small benchmark wrappers
# -------------------------

function nfft_adjoint_cpu!(i_out, i_buf, aplans, ksp_data)
    # Deliberately not zeroing inside if you want pure operator timing.
    # Uncomment if you want full accumulated-operator timing:
    # fill!(i_out, 0)

    @inbounds for (s, plan) in enumerate(aplans)
        mul!(i_buf, plan, @view(ksp_data[:, :, s]))
        i_out .+= i_buf
    end

    return i_out
end

function nfft_forward_cpu!(k_out, plans, img)
    # fill!(k_out, 0)

    @inbounds for (s, plan) in enumerate(plans)
        Y = @view k_out[:, :, s]
        mul!(Y, plan, img)
    end

    return k_out
end

function ndft_adjoint_cpu!(x_out, x_buf, As, ksp_data)
    # fill!(x_out, 0)

    @inbounds for s in eachindex(As)
        A = As[s]
        Y = @view ksp_data[:, :, s]       # J × Z
        mul!(x_buf, adjoint(A), Y)        # M × Z = (M × J) * (J × Z)
        x_out .+= x_buf
    end

    return x_out
end

function ndft_forward_cpu!(k_out, As, x_in)
    # fill!(k_out, 0)

    @inbounds for s in eachindex(As)
        A = As[s]
        Y = @view k_out[:, :, s]          # J × Z
        mul!(Y, A, x_in)                  # J × Z = (J × M) * (M × Z)
    end

    return k_out
end

function ndft_adjoint_gpu!(x_out_gpu, x_buf_gpu, As_gpu, ksp_data_gpu)
    # fill!(x_out_gpu, 0)

    @inbounds for s in eachindex(As_gpu)
        Y = @view ksp_data_gpu[:, :, s]
        mul!(x_buf_gpu, adjoint(As_gpu[s]), Y)
        x_out_gpu .+= x_buf_gpu
    end

    CUDA.synchronize()
    return x_out_gpu
end

function ndft_forward_gpu!(k_out_gpu, As_gpu, x_in_gpu)
    # fill!(k_out_gpu, 0)

    @inbounds for s in eachindex(As_gpu)
        Y = @view k_out_gpu[:, :, s]
        mul!(Y, As_gpu[s], x_in_gpu)
    end

    CUDA.synchronize()
    return k_out_gpu
end

# -------------------------
# Main sweep
# -------------------------

for shots in shots_list, J in J_list, Z in Z_list

    println("\n============================================================")
    println("Benchmarking shots=$shots, J=$J, Z=$Z")
    println("============================================================")

    idims = (Z, Z, Z)
    Nx, Ny, Nz = idims
    M = Nx * Ny

    key = "shots=$(shots)_J=$(J)_Z=$(Z)"

    result_dict[key] = Dict{String,Any}(
        "params" => Dict(
            "shots" => shots,
            "J" => J,
            "Z" => Z,
            "idims" => idims,
            "Nx" => Nx,
            "Ny" => Ny,
            "Nz" => Nz,
            "M" => M,
            "dtype" => "ComplexF32",
        ),
        "setup_times" => Dict{String,Any}(),
        "benchmarks" => Dict{String,Any}(),
    )

    # -------------------------
    # Dummy data
    # -------------------------

    ksp_traj = [rand(Float32, 2, J) .- Float32(0.5) for _ in 1:shots]
    ksp_data = rand(ComplexF32, J, Z, shots)

    img_in = rand(ComplexF32, idims)
    x_in = reshape(img_in, M, Z)

    # -------------------------
    # NFFT CPU
    # -------------------------

    if RUN_NFFT_CPU
        println("Building NFFT.jl CPU plans...")

        t_setup = @elapsed begin
            plans = [NFFT.plan_nfft(traj, idims, dims=1:2, reltol=1e-6) for traj in ksp_traj]
            aplans = adjoint.(plans)
        end

        result_dict[key]["setup_times"]["nfft_cpu_plan_seconds"] = t_setup

        i_out = zeros(ComplexF32, idims)
        i_buf = zeros(ComplexF32, idims)
        k_out_nfft = zeros(ComplexF32, J, Z, shots)

        println("NFFT.jl adjoint (CPU):")
        res = @benchmark nfft_adjoint_cpu!(
            $i_out,
            $i_buf,
            $aplans,
            $ksp_data,
        )
        result_dict[key]["benchmarks"]["nfft_cpu_adjoint"] = res

        println("NFFT.jl forward (CPU):")
        res = @benchmark nfft_forward_cpu!(
            $k_out_nfft,
            $plans,
            $img_in,
        )
        result_dict[key]["benchmarks"]["nfft_cpu_forward"] = res
    end

    # -------------------------
    # NDFT CPU
    # -------------------------

    if RUN_NDFT_CPU || RUN_NDFT_GPU
        println("Building NDFT matrices...")

        t_setup = @elapsed begin
            As = [
                DirectNDFT2DBench.ndft_matrix(traj[1, :], traj[2, :], Nx, Ny)
                for traj in ksp_traj
            ]
        end

        result_dict[key]["setup_times"]["ndft_matrix_seconds"] = t_setup

        # Useful to store explicit matrix memory estimate
        result_dict[key]["params"]["ndft_matrix_bytes_total"] =
            sum(sizeof(A) for A in As)
    end

    if RUN_NDFT_CPU
        x_out = zeros(ComplexF32, M, Z)
        x_buf = zeros(ComplexF32, M, Z)
        k_out_ndft = zeros(ComplexF32, J, Z, shots)

        println("NDFT adjoint (CPU):")
        res = @benchmark ndft_adjoint_cpu!(
            $x_out,
            $x_buf,
            $As,
            $ksp_data,
        )
        result_dict[key]["benchmarks"]["ndft_cpu_adjoint"] = res

        println("NDFT forward (CPU):")
        res = @benchmark ndft_forward_cpu!(
            $k_out_ndft,
            $As,
            $x_in,
        )
        result_dict[key]["benchmarks"]["ndft_cpu_forward"] = res
    end

    # -------------------------
    # NDFT GPU
    # -------------------------

    if RUN_NDFT_GPU
        println("Moving NDFT matrices/data to GPU...")

        t_setup = @elapsed begin
            As_gpu = cu.(As)
            ksp_data_gpu = cu(ksp_data)
            x_in_gpu = cu(x_in)
        end

        result_dict[key]["setup_times"]["ndft_gpu_transfer_seconds"] = t_setup
        println("allocating output memory on GPU...")
        x_out_gpu = CUDA.zeros(ComplexF32, M, Z)
        x_buf_gpu = CUDA.zeros(ComplexF32, M, Z)
        k_out_gpu = CUDA.zeros(ComplexF32, J, Z, shots)

        println("NDFT adjoint (GPU):")
        res = @benchmark ndft_adjoint_gpu!(
            $x_out_gpu,
            $x_buf_gpu,
            $As_gpu,
            $ksp_data_gpu,
        )
        result_dict[key]["benchmarks"]["ndft_gpu_adjoint"] = res

        println("NDFT forward (GPU):")
        res = @benchmark ndft_forward_gpu!(
            $k_out_gpu,
            $As_gpu,
            $x_in_gpu,
        )
        result_dict[key]["benchmarks"]["ndft_gpu_forward"] = res

        CUDA.reclaim()
    end

    # -------------------------
    # FINUFFT CPU
    # -------------------------

    if RUN_FINUFFT_CPU
        println("Building FINUFFT CPU plans...")

        ksp_data_shots = [copy(@view ksp_data[:, :, s]) for s in 1:shots]

        i_out_fin = zeros(ComplexF32, idims)
        i_buf_fin = zeros(ComplexF32, idims)
        k_out_fin = [zeros(ComplexF32, J, Z) for _ in 1:shots]

        t_setup = @elapsed begin
            fin_fplans, fin_aplans =
                make_finufft2d_cpu_plans(ksp_traj, Nx, Ny, Z; eps=FIN_EPS)
        end

        result_dict[key]["setup_times"]["finufft_cpu_plan_seconds"] = t_setup

        println("FINUFFT adjoint (CPU):")
        res = @benchmark finufft_adjoint_cpu!(
            $i_out_fin,
            $i_buf_fin,
            $fin_aplans,
            $ksp_data_shots,
        )
        result_dict[key]["benchmarks"]["finufft_cpu_adjoint"] = res

        println("FINUFFT forward (CPU):")
        res = @benchmark finufft_forward_cpu!(
            $k_out_fin,
            $fin_fplans,
            $i_out_fin,
        )
        result_dict[key]["benchmarks"]["finufft_cpu_forward"] = res

        destroy_finufft_plans!(fin_fplans)
        destroy_finufft_plans!(fin_aplans)
    end

    # -------------------------
    # FINUFFT GPU
    # -------------------------

    if RUN_FINUFFT_GPU
        println("Building FINUFFT GPU plans...")

        # Rebuild shot-list if FINUFFT CPU was skipped
        if !(@isdefined ksp_data_shots)
            ksp_data_shots = [copy(@view ksp_data[:, :, s]) for s in 1:shots]
        end

        ksp_data_gpu_shots = [cu(ksp_data_shots[s]) for s in 1:shots]

        i_out_fin_gpu = CUDA.zeros(ComplexF32, idims)
        i_buf_fin_gpu = CUDA.zeros(ComplexF32, idims)
        k_out_fin_gpu = [CUDA.zeros(ComplexF32, J, Z) for _ in 1:shots]

        t_setup = @elapsed begin
            fin_fplans_gpu, fin_aplans_gpu =
                make_finufft2d_gpu_plans(ksp_traj, Nx, Ny, Z; eps=FIN_EPS)
        end

        result_dict[key]["setup_times"]["finufft_gpu_plan_seconds"] = t_setup

        println("FINUFFT adjoint (GPU):")
        res = @benchmark finufft_adjoint_gpu!(
            $i_out_fin_gpu,
            $i_buf_fin_gpu,
            $fin_aplans_gpu,
            $ksp_data_gpu_shots,
        )
        result_dict[key]["benchmarks"]["finufft_gpu_adjoint"] = res

        println("FINUFFT forward (GPU):")
        res = @benchmark finufft_forward_gpu!(
            $k_out_fin_gpu,
            $fin_fplans_gpu,
            $i_out_fin_gpu,
        )
        result_dict[key]["benchmarks"]["finufft_gpu_forward"] = res

        destroy_cufinufft_plans!(fin_fplans_gpu)
        destroy_cufinufft_plans!(fin_aplans_gpu)

        CUDA.reclaim()
    end

    # -------------------------
    # Incremental save
    # -------------------------

    println("Saving intermediate results to $out_fname")
    JLD2.@save out_fname result_dict

    GC.gc()
end

JLD2.@save out_fname result_dict
println("\nDone. Saved benchmark results to $out_fname")