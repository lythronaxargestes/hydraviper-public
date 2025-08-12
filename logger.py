from comet_ml import Experiment
import numpy as np

class CometSummaryWriter():
    def __init__(self, comet_api_key, comet_proj_name, comet_workspace, exp_name):
        if (comet_api_key is not None and comet_proj_name is not None and
                comet_workspace is not None):
            self.log_to_comet = True
            self.experiment = Experiment(api_key=comet_api_key,
                project_name=comet_proj_name, workspace=comet_workspace)
            self.experiment.set_name(exp_name)
        else:
            self.log_to_comet = False
            self.experiment = None
        self.agent = None

    def set_agent(self, agent):
        self.agent = agent

    def add_scalar(self, tag, scalar_value, global_iter=None):
        if self.log_to_comet:
            self.experiment.log_metric(tag, scalar_value, epoch=global_iter)

    def add_scalars(self, main_tag, tag_scalar_dict, global_iter=None):
        if self.log_to_comet:
            self.experiment.log_metrics(tag_scalar_dict, prefix=main_tag, epoch=global_iter)

    def add_scalar_by_agent(self, main_tag, tag_scalars, global_iter=None):
        if self.agent is not None:
            scalar_dict = {f"agent_{self.agent}": tag_scalars[self.agent]}
        else:
            scalar_dict = {f"agent_{i}": value for i, value in enumerate(tag_scalars)}
        scalar_dict["sum"] = np.sum(tag_scalars)
        self.add_scalars(main_tag, scalar_dict, global_iter)
