from datetime import datetime
from sweep_bcap_ablation_base import run_filtered_ablation, BASE_ABLATION

# Added minutes and seconds to ensure unique output files
OUTPUT_FILE = f"dsrl_bcap_ablation_discriminator_log_odds_{datetime.now().strftime('%d-%m-%H-%M-%S')}.txt"

ABLATIONS = {
    "main-result": {
        "params": {k: {"values": v} for k, v in BASE_ABLATION.items()}
    },
    # "expert-traj-num": {
    #     "params": {k: {"values": v} for k, v in {**BASE_ABLATION, "traj_num": [50, 100]}.items()}
    # },
}

if __name__ == "__main__":
    run_filtered_ablation("discriminator-log_odds", ABLATIONS, OUTPUT_FILE)

# cd /common/home/users/d/dmk.nguyen.2024/*projects/*neurips/bcrl/ && python sweep_bcap_ablation_discriminator_log_odds.py
