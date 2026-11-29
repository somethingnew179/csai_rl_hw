import numpy as np
import torch
import source

from ... import rl
from ...simulators import go_env


def encode_observations(boards):
    """Pack board labels, signed komi and capture difference into three planes.

    Komi is divided by ``NUM_POINTS + KOMI`` and captures by ``NUM_POINTS``.
    Plain boards, such as the imitation data, have zero-valued extra planes.
    """
    board_values = torch.as_tensor(np.stack([np.asarray(board) for board in boards])).float()
    features = torch.tensor(
        [[getattr(board, "komi", 0.0) / (go_env.NUM_POINTS + go_env.KOMI),
          getattr(board, "capture_difference", 0) / go_env.NUM_POINTS]
         for board in boards],
        dtype=torch.float32,
    )
    planes = features[:, :, None, None].expand(-1, -1, go_env.BOARD_SIZE, go_env.BOARD_SIZE)
    return torch.cat([board_values[:, None], planes], dim=1)


@torch.no_grad()
def choose_action(policy, board, T=0):
    """Choose a legal action using the board and its attached scalar features.

    Evaluate the policy on one board, mask illegal moves, and pass the
    remaining logits to ``rl.utils.sample_action``.

    Parameters
    ----------
    policy : torch.nn.Module
        Maps a board to the logits of all actions.
    board : numpy.ndarray
        Board of shape ``(9, 9)`` from the point of view of the player to move.
        ``GoBoard`` also supplies signed komi and capture difference; plain
        boards supply zero for both, as in the imitation data.
    T : float
        Temperature of the choice, see ``rl.utils.sample_action``. ``T = 0``
        always takes the most likely action.

    Returns
    -------
    int
        Index of the chosen action.
    """
    if isinstance(board, go_env.GoBoard):
        observation = encode_observations([board])
    else:
        observation = torch.as_tensor(board, dtype=torch.long).unsqueeze(0)

    logits = policy(observation.to(rl.train_loop._model_device(policy)))[0]
    legal_mask = torch.as_tensor(go_env.legal_mask(board), device=logits.device)
    return rl.utils.sample_action(logits.masked_fill(~legal_mask, -torch.inf), T=T)
