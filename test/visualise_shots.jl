include("visualise_common.jl")
set_paper_theme!()

shots_list = [25, 50, 100, 200, 400, 800]
J_list     = [20, 100]
Z_list     = [60, 160]
out_fname  = "output/shots_ndft_nufft_finufft_benchmarks.jld2"

result_dict = load_results(out_fname)
combo_list = [(J, Z) for J in J_list for Z in Z_list]

# Portrait, compact shared-x layout. Each row is a condition; columns are directions.
fig = Figure(size=(950, 1500))

for (row, (J, Z)) in enumerate(combo_list)
    ax_fwd = Axis(
        fig[row, 1],
        title  = row == 1 ? "Forward" : "",
        xlabel = "",
        ylabel = "J=$(J), N=$(Z)\nTime (ms)",
        xticks = shots_list,
        yticks = ms_log_ticks(),
        yscale = log10,
    )
    nice_log_axis!(ax_fwd)
    row != length(combo_list) && hide_redundant_x!(ax_fwd)

    ax_adj = Axis(
        fig[row, 2],
        title  = row == 1 ? "Adjoint" : "",
        xlabel = "",
        ylabel = "",
        xticks = shots_list,
        yticks = ms_log_ticks(),
        yscale = log10,
    )
    nice_log_axis!(ax_adj)
    hide_redundant_y!(ax_adj)
    row != length(combo_list) && hide_redundant_x!(ax_adj)

    if row == length(combo_list)
        rotate_xlabels!(ax_fwd; angle=π/6)
        rotate_xlabels!(ax_adj; angle=π/6)
    end

    fixed = (; J, Z, shots=0)
    plot_method_series!(ax_fwd, result_dict, shots_list, fixed; vary=:shots, direction="forward")
    plot_method_series!(ax_adj, result_dict, shots_list, fixed; vary=:shots, direction="adjoint")
end

Label(fig[0, :], "Runtime scaling with number of shots", fontsize=28, font=:bold)
Label(fig[length(combo_list)+1, :], "Number of shots", fontsize=22)
shared_method_legend!(fig, fig[length(combo_list)+2, :]; nbanks=1)

colgap!(fig.layout, 12)
rowgap!(fig.layout, 6)
display(fig)
save_png_pdf(fig, "output/shots_benchmark_overview")
