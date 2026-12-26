# Correction to the Discussion of Fig. 4 in the PrefixGPT paper

While preparing the discussion of Fig. 4 in [Section 4.3 of our PrefixGPT paper (p. 20813)](https://ojs.aaai.org/index.php/AAAI/article/download/39220/43181#page=6), we made a transcription error. We inadvertently copied the 32-bit mean area-delay product (ADP) of ArithTree, 185.15 µm²·ns, into the text as the 48-bit mean ADP of PrefixGPT. The values plotted in Fig. 4 are correct.

For 32-bit, we overstated PrefixGPT's performance. Its actual mean ADP was 96.14 µm²·ns, 5.5% higher than the 91.14 µm²·ns we reported in Section 4.3.

For 48-bit, we understated PrefixGPT's performance. Its actual mean ADP was 157.65 µm²·ns, 14.9% lower than the 185.15 µm²·ns we reported in Section 4.3.

**Corrected mean ADP results for 32-bit and 48-bit adders**

Mean ADP values are in µm²·ns.

| Bit width | PrefixGPT in Section 4.3 | PrefixGPT in Fig. 4 (correct) | ArithTree | Reduction relative to ArithTree |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 91.14 | **96.14** | 185.15 | 48.1% |
| 48 | 185.15 | **157.65** | 559.47 | 71.8% |

These corrections also affect the comparison with ArithTree in Section 4.3. The reduction in mean ADP is revised from 71.9% to **48.1%** for 32-bit adders and from 79.1% to **71.8%** for 48-bit adders.

The conclusion that PrefixGPT achieves a lower mean ADP than ArithTree at all four bit widths remains unchanged.

We provide the [full statistics for Fig. 4](./fig4_adp.csv), including the mean, population standard deviation, minimum, and maximum ADP for each method and bit width.
