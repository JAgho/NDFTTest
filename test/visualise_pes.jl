include("visualise_common.jl")
set_paper_theme!()

shots_list = [100]
J_list     = [20, 40, 80, 120, 200, 400, 800, 1000]
Z_list     = [60, 128]
out_fname  = "output/pe_ndft_nufft_finufft_benchmarks.jld2"

result_dict = load_results(out_fname)
panel_list = [(shots, Z) for shots in shots_list for Z in Z_list]

# Compact shared-x layout: columns are image size, rows are forward/adjoint.
fig = Figure(size=(1120, 780))

for (col, (shots, Z)) in enumerate(panel_list)
    pos, lab = shifted_first_tick(J_list; dx=-20)
    pos .+= 20
    ax_fwd = Axis(
        fig[1, col],
        title  = "Forward, N=$(Z)",
        xlabel = "",
        ylabel = col == 1 ? "Time (ms)" : "",
        xticks = (pos, lab),
        yticks = ms_log_ticks(),
        yscale = log10,
    )
    nice_log_axis!(ax_fwd)
    hide_redundant_x!(ax_fwd)
    col != 1 && hide_redundant_y!(ax_fwd)

    ax_adj = Axis(
        fig[2, col],
        title  = "Adjoint, N=$(Z)",
        xlabel = "",
        ylabel = col == 1 ? "Time (ms)" : "",
        xticks = (pos, lab),
        yticks = ms_log_ticks(),
        yscale = log10,
    )
    nice_log_axis!(ax_adj)
    rotate_xlabels!(ax_adj; angle=π/5)
    col != 1 && hide_redundant_y!(ax_adj)

    fixed = (; shots, Z, J=0)
    plot_method_series!(ax_fwd, result_dict, J_list, fixed; vary=:J, direction="forward")
    plot_method_series!(ax_adj, result_dict, J_list, fixed; vary=:J, direction="adjoint")
end

Label(fig[0, :], "Runtime scaling with phase encodes per shot", fontsize=28, font=:bold)
Label(fig[3, :], "Phase encodes per shot", fontsize=22)
shared_method_legend!(fig, fig[4, :])

colgap!(fig.layout, 14)
rowgap!(fig.layout, 8)
display(fig)
save_png_pdf(fig, "output/phase_encodes_per_shot_scaling")
