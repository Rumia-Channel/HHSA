echo "WAITING_FOR_WAVE0_33241 $(date -u +%H:%M:%SZ)"
while kill -0 33241 2>/dev/null; do sleep 5; done
echo "WAVE0_DONE_EXTRACTING $(date -u +%H:%M:%SZ)"
tar -xzf /workspace/logs/wave1_2_3_bundle.tar.gz -C /workspace/HHSA \
  && mv /workspace/HHSA/_wave123_script/run_wave1_2_3.sh /workspace/logs/run_wave1_2_3.sh \
  && rmdir /workspace/HHSA/_wave123_script \
  && chmod +x /workspace/logs/run_wave1_2_3.sh \
  && exec bash /workspace/logs/run_wave1_2_3.sh
