for job_id in $(seq 62060230 62060250); do
    scancel $job_id
done
