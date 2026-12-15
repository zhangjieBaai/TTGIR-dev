select_gpu() {
    local idx util free
    while read -r idx util free; do
        if ((free>=850)); then
            export GPU_ID="$idx"
            echo "Selected GPU $idx, $util% utilization and $free MiB free" >&2
            return 0
        fi
    done < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits | tr -d , | sort -nk2,2 -k3,3nr)
    return 1
}
select_gpu || return 1
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
