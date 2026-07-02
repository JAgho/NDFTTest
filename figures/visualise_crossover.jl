include("visualise_common.jl")
set_paper_theme!()

using Printf
using GLMakie
using LaTeXStrings

# -------------------------
# Config
# -------------------------

in_fname = "output/all_ndft_nufft_finufft_benchmarks.jld2"

shots_list = [25, 50, 100, 200]
J_list     = [20, 40, 80, 120, 200]
Z_list     = [60, 100, 128, 160, 200]

# Speedup comparison: speedup = T_ref / T_cmp.
# Values > 1 mean cmp_prefix is faster.
ref_prefix = "finufft_gpu"
cmp_prefix = "ndft_gpu"

out_stem = "output/speedup_heatmap_$(ref_prefix)_vs_$(cmp_prefix)"

# Plot controls
const HEATMAP_CMAP = :magma

# Cell text controls.
# Positive CELL_TEXT_DX_FRAC shifts text right by this fraction of local cell width.
# Positive CELL_TEXT_DY_FRAC shifts text upward by this fraction of local cell height.
const CELL_TEXT_DX_FRAC = 0.025
const CELL_TEXT_DY_FRAC = 0.00
const CELL_TEXT_FONTSIZE = 12

# Axis padding controls.
# These are fractions of local edge-cell spacing.
const X_PAD_FRAC = 0.70
const Y_PAD_FRAC = 0.60

# -------------------------
# Helpers
# -------------------------

function speedup_matrix(result_dict, shots, J_list, Z_list, ref_key, cmp_key)
    H = fill(NaN, length(J_list), length(Z_list))

    for (iJ, J) in enumerate(J_list), (iZ, Z) in enumerate(Z_list)
        tref = get_time_ms(result_dict, shots, J, Z, ref_key)
        tcmp = get_time_ms(result_dict, shots, J, Z, cmp_key)

        if isfinite(tref) && isfinite(tcmp) && tref > 0 && tcmp > 0
            H[iJ, iZ] = tref / tcmp
        end
    end

    return H
end

function finite_log_range(mats; lo=0.0)
    vals = Float64[]

    for H in mats
        L = log10.(H)
        append!(vals, L[isfinite.(L)])
    end

    isempty(vals) && return (0.0, 1.0)

    hi = max(maximum(vals), 0.25)
    return (lo, hi)
end

function cell_label(v)
    if !isfinite(v)
        return ""
    elseif v >= 100
        return @sprintf("%.0f", v)
    elseif v >= 10
        return @sprintf("%.1f", v)
    else
        return @sprintf("%.2f", v)
    end
end

function text_color_for_cell(v)
    !isfinite(v) && return :white

    # For :magma, high values become bright yellow/cream;
    # black text is much more readable there.
    return v >= 12 ? :black : :white
end

function local_step(vals, i)
    n = length(vals)
    n == 1 && return 1.0

    if i == 1
        return vals[2] - vals[1]
    elseif i == n
        return vals[end] - vals[end - 1]
    else
        return 0.5 * (vals[i + 1] - vals[i - 1])
    end
end

function padded_lims(vals; padfrac=0.6)
    n = length(vals)
    n == 1 && return (vals[1] - 1, vals[1] + 1)

    left_step  = vals[2] - vals[1]
    right_step = vals[end] - vals[end - 1]

    return (
        vals[1]   - padfrac * left_step,
        vals[end] + padfrac * right_step,
    )
end

function add_cell_labels!(
    ax,
    J_list,
    Z_list,
    H;
    dx_frac=CELL_TEXT_DX_FRAC,
    dy_frac=CELL_TEXT_DY_FRAC,
    fontsize=CELL_TEXT_FONTSIZE,
)
    for (iJ, J) in enumerate(J_list), (iZ, Z) in enumerate(Z_list)
        v = H[iJ, iZ]
        isfinite(v) || continue

        dx = dx_frac * local_step(J_list, iJ)
        dy = dy_frac * local_step(Z_list, iZ)

        text!(
            ax,
            J + dx,
            Z + dy;
            text = cell_label(v),
            align = (:center, :center),
            justification = :center,
            fontsize = fontsize,
            font = :bold,
            color = text_color_for_cell(v),
            strokewidth = 1.25,
            strokecolor = text_color_for_cell(v) == :white ? (:black, 0.45) : (:white, 0.35),
        )
    end
end

# -------------------------
# Load/build matrices
# -------------------------

result_dict = load_results(in_fname)

directions = ["forward", "adjoint"]
all_H = Dict{Tuple{String,Int}, Matrix{Float64}}()

for dir in directions, shots in shots_list
    all_H[(dir, shots)] = speedup_matrix(
        result_dict,
        shots,
        J_list,
        Z_list,
        "$(ref_prefix)_$(dir)",
        "$(cmp_prefix)_$(dir)",
    )
end

log_clims = finite_log_range(values(all_H); lo=0.0)

xlims_padded = padded_lims(J_list; padfrac=X_PAD_FRAC)
ylims_padded = padded_lims(Z_list; padfrac=Y_PAD_FRAC)

# -------------------------
# Plot
# -------------------------

# Portrait: each row is shot count, columns are forward/adjoint.
fig = Figure(size=(880, 1380))

for (row, shots) in enumerate(shots_list)
    for (col, dir) in enumerate(directions)
        H = all_H[(dir, shots)]
        L = log10.(H)

        ax = Axis(
            fig[row, col],
            title = row == 1 ? uppercasefirst(dir) : "",
            xlabel = "",
            ylabel = "",
            xticks = J_list,
            yticks = Z_list,
            limits = (xlims_padded, ylims_padded),
        )

        # Remove redundant decorations while keeping grid structure readable.
        row != length(shots_list) && hide_redundant_x!(ax)
        col != 1 && hide_redundant_y!(ax)

        # Bottom row only: keep x ticks. Slight rotation helps with 120/200 spacing.
        row == length(shots_list) && rotate_xlabels!(ax; angle=π/6)

        heatmap!(
            ax,
            J_list,
            Z_list,
            L;
            colormap = HEATMAP_CMAP,
            colorrange = log_clims,
        )

        add_cell_labels!(ax, J_list, Z_list, H)

        # Compact row label on the left only.
        if col == 1
            Label(
                fig[row, 0],
                "shots = $(shots)",
                rotation = pi / 2,
                fontsize = 18,
                font = :bold,
                tellheight = false,
            )
        end
    end
end

Label(
    fig[0, 1:2],
    "Speedup: $(TITLE_LOOKUP[ref_prefix]) / $(TITLE_LOOKUP[cmp_prefix])",
    fontsize = 26,
    font = :bold,
)

Label(
    fig[length(shots_list)+1, 1:2],
    "Phase encodes per shot",
    fontsize = 20,
)

Label(
    fig[1:length(shots_list), -1],
    "Image size",
    rotation = pi / 2,
    fontsize = 20,
    tellheight = false,
)

Colorbar(
    fig[1:length(shots_list), 3],
    limits = log_clims,
    colormap = HEATMAP_CMAP,
    label = L"\log_{10}(T_\mathrm{ref}/T_\mathrm{candidate})",
    ticklabelsize = 15,
    labelsize = 18,
)

Label(
    fig[length(shots_list)+2, 1:3],
    "Cell labels show speedup; values >1 mean $(TITLE_LOOKUP[cmp_prefix]) is faster.",
    fontsize = 14,
)

# Tighten the layout without crowding labels.
colgap!(fig.layout, 4)
rowgap!(fig.layout, 2)

display(fig)
save_png_pdf(fig, out_stem)
println("Saved speedup heatmap to $(out_stem).png")