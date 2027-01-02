# Stage 4G · Mixed English speech

The [CPU study](../../tools/stage4g_cpu_pooling.ipynb) reused Stage 4E Dawn Chorus predictions. The same 156 synthetic and 294 genuine mixtures appear in each of ten three-fold speaker partitions. Counts are averages. Thresholds target 5% false alarms on training speakers.

Averaging adapted AASIST4 scores detected 70.4 fakes with 17.7 false alarms. The Stage 4E mean detected 62.9 with 16.9 false alarms. Five quality measurements alone detected 85 with 21 false alarms. This control suggests label-correlated acoustic differences. Only seven synthetic speaker IDs are available. These results do not justify deployment.

[Summary](stage4g_summary.csv) · [Partition results](stage4g_folds.csv)

The [dual-T4 follow-up](../../tools/stage4g_dual_t4.ipynb) tests spectral attenuation and matched interference across four languages. Fresh inference is pending. Check changes.csv for both newly harmed and recovered recordings.
