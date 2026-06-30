using JLD2
using BenchmarkTools
using Statistics
using GLMakie
using LaTeXStrings
using Printf

# -------------------------
# Paper-ready plotting defaults
# -------------------------

const METHOD_SPECS = [
    ("nfft_cpu",    "NFFT.jl CPU", :black,      :circle),
    ("ndft_cpu",    "NDFT CPU",    :dodgerblue, :rect),
    ("ndft_gpu",    "NDFT GPU",    :red3,       :utriangle),
    ("finufft_cpu", "FINUFFT CPU", :darkgreen,  :diamond),
    ("finufft_gpu", "FINUFFT GPU", :darkorange, :xcross),
]

const TITLE_LOOKUP = Dict(
    "nfft_cpu"    => "NFFT.jl CPU",
    "ndft_cpu"    => "NDFT CPU",
    "ndft_gpu"    => "NDFT GPU",
    "finufft_cpu" => "FINUFFT CPU",
    "finufft_gpu" => "FINUFFT GPU",
)

function set_paper_theme!()
    set_theme!(
        Theme(
            fontsize = 22,
            Axis = (
                titlesize = 22,
                xlabelsize = 22,
                ylabelsize = 22,
                xticklabelsize = 17,
                yticklabelsize = 17,
                xgridvisible = true,
                ygridvisible = true,
                xgridcolor = (:gray, 0.16),
                ygridcolor = (:gray, 0.16),
                spinewidth = 1.3,
                xticksize = 7,
                yticksize = 7,
                xtickwidth = 1.3,
                ytickwidth = 1.3,
            ),
            Legend = (
                labelsize = 18,
                titlesize = 19,
                patchsize = (34, 16),
                rowgap = 5,
                colgap = 14,
            ),
            Lines = (linewidth = 3.1,),
            Scatter = (markersize = 10,),
            Colorbar = (
                labelsize = 20,
                ticklabelsize = 16,
                width = 22,
            ),
        )
    )
end

trial_time_ms(trial) = median(trial).time / 1e6

function load_results(fname)
    d = JLD2.load(fname)
    return haskey(d, "result_dict") ? d["result_dict"] : d
end

function get_trial(result_dict, shots, J, Z, benchkey)
    key = "shots=$(shots)_J=$(J)_Z=$(Z)"
    haskey(result_dict, key) || return nothing
    entry = result_dict[key]
    haskey(entry, "benchmarks") || return nothing
    b = entry["benchmarks"]
    haskey(b, benchkey) || return nothing
    tr = b[benchkey]
    tr === nothing && return nothing
    return tr
end

function get_time_ms(result_dict, shots, J, Z, benchkey)
    tr = get_trial(result_dict, shots, J, Z, benchkey)
    tr === nothing && return NaN
    try
        return trial_time_ms(tr)
    catch err
        @warn "Skipping invalid trial" shots J Z benchkey err
        return NaN
    end
end

function collect_series(result_dict, xvals, fixed; vary::Symbol, benchkey::String)
    xs = Int[]
    ys = Float64[]
    for x in xvals
        shots = vary === :shots ? x : fixed.shots
        J     = vary === :J     ? x : fixed.J
        Z     = vary === :Z     ? x : fixed.Z
        t = get_time_ms(result_dict, shots, J, Z, benchkey)
        isfinite(t) || continue
        push!(xs, x)
        push!(ys, t)
    end
    return xs, ys
end

function plot_method_series!(ax, result_dict, xvals, fixed; vary::Symbol, direction::String)
    for (prefix, label, color, marker) in METHOD_SPECS
        xs, ys = collect_series(result_dict, xvals, fixed; vary=vary, benchkey="$(prefix)_$(direction)")
        if length(xs) >= 2
            lines!(ax, xs, ys; color=color, linewidth=3.1)
            scatter!(ax, xs, ys; color=color, marker=marker, markersize=10)
        elseif length(xs) == 1
            scatter!(ax, xs, ys; color=color, marker=marker, markersize=12)
        end
    end
end

function shared_method_legend!(fig, pos; orientation=:horizontal, nbanks=1)
    elems = [
        [LineElement(color=color, linewidth=3.1), MarkerElement(color=color, marker=marker, markersize=12)]
        for (_, _, color, marker) in METHOD_SPECS
    ]
    labels = [label for (_, label, _, _) in METHOD_SPECS]
    Legend(pos, elems, labels, "Method"; orientation, framevisible=false, nbanks)
end

function save_png_pdf(fig, stem::AbstractString)
    mkpath(dirname(stem))
    save(stem * ".png", fig; px_per_unit=2)
    try
        save(stem * ".pdf", fig)
    catch err
        @warn "PDF save failed for GLMakie backend; PNG was saved" stem err
    end
end

function ms_log_ticks(; vals=(0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000))
    labels = [v < 1 ? @sprintf("%.2g", v) : @sprintf("%.0f", v) for v in vals]
    return (collect(vals), labels)
end

function nice_log_axis!(ax)
    # Pass yscale=log10 in the Axis constructor.
    ax.yminorgridvisible = true
    ax.yminorgridcolor = (:gray, 0.08)
    ax.yticks = ms_log_ticks()
end

function rotate_xlabels!(ax; angle=π/4)
    ax.xticklabelrotation = angle
    ax.xticklabelalign = (:right, :center)
end

# hacks to fix some broken labels for our sample positions
function shifted_first_tick(vals; dx=-8)
    pos = Float64.(vals)
    labels = string.(vals)
    !isempty(pos) && (pos[1] += dx)
    return (pos, labels)
end

function hide_redundant_x!(ax)
    ax.xlabel = ""
    ax.xticklabelsvisible = false
    ax.xticksvisible = true
end

function hide_redundant_y!(ax)
    ax.ylabel = ""
    ax.yticklabelsvisible = false
    ax.yticksvisible = true
end

function common_panel_label!(fig, pos, txt; fontsize=22)
    Label(fig[pos...], txt; fontsize=fontsize)
end
