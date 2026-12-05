# Evaluation and plotting materials

`figure7.csv` transcribes all 144 percentages printed in the original Figure 7. The clean accuracy and the five corruption-level accuracies are separate measurements. Run `python plot_figure7.py` in an environment with Matplotlib to regenerate `adv_train.pdf`. Common-corruption accuracy concerns the benchmark of Hendrycks and Dietterich.

`audit_refinement.py` measures **Number** (the count of changed RGB channel–pixel elements) and **Intensity** (the mean absolute difference over all RGB elements) on saved, equal-size, 8-bit RGB images. It accepts recorded class labels for an optional classification check. A before/after image comparison alone does not establish successful refinement. The original adversarial input must already have satisfied its classification criterion, at least one nonzero change must have been removed, and the final prediction must meet the required criterion.

```sh
python audit_refinement.py original.png evaluated.png
```

For Figures 4–6, run \`python plot_figures4_to_6.py ORIGINAL_FIGURE_DIR OUTPUT_DIR\` with PyMuPDF, NumPy, Pillow and Matplotlib installed. The input directory must contain the original author artwork (\`structure.pdf\`, \`GMA_5.pdf\` and \`GMA_6.pdf\`). The script reads the original image panels and vector marks. The two unmodified ResNet labels 0.999231 and 0.999239 for the third image in Figure 5 are present in the original source artwork.

## Experimental protocol and archived scripts

The authors confirm that the 1,000-image ImageNet evaluation used manually segmented foreground masks. The CIFAR-10 and RSCD supplementary training samples used mask-free scoring. The targeted results require the designated target class to be retained, whereas untargeted results require a class different from the original prediction.

The target-ablation and Figure 7 sample-generation scripts in the original archive are earlier prototypes. Their target-label check and mask handling differ from the final reported experiments. The complete gradient-only and magnitude-only quantitative comparison records are no longer available.
