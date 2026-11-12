import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    audio_lengths = torch.Tensor([item["mix"].shape[-1] for item in dataset_items])

    mix_audio_list = [item["mix"].squeeze(0) for item in dataset_items]
    s1_audio_list = [item["s1"].squeeze(0) for item in dataset_items]
    s2_audio_list = [item["s2"].squeeze(0) for item in dataset_items]
    v1_audio_list = [item["s2"].squeeze(0) for item in dataset_items]
    v2_audio_list = [item["s2"].squeeze(0) for item in dataset_items]

    emb_s1 = pad_sequence(
        v1_audio_list,
        batch_first=True,
        padding_value=0.0,
    )

    emb_s2 = pad_sequence(
        v2_audio_list,
        batch_first=True,
        padding_value=0.0,
    )

    mix_audio = pad_sequence(
        mix_audio_list,
        batch_first=True,
        padding_value=0.0,
    ).unsqueeze(1)

    s1_audio = pad_sequence(
        s1_audio_list,
        batch_first=True,
        padding_value=0.0,
    ).unsqueeze(1)

    s2_audio = pad_sequence(
        s2_audio_list,
        batch_first=True,
        padding_value=0.0,
    ).unsqueeze(1)

    return {
        "mix": mix_audio,
        "s1": s1_audio,
        "s2": s2_audio,
        "audio_lengths": audio_lengths,
        "mix_audio_path": [item["mix_audio_path"] for item in dataset_items],
        "s1_audio_path": [item["s1_audio_path"] for item in dataset_items],
        "s2_audio_path": [item["s2_audio_path"] for item in dataset_items],
        "emb_s1": emb_s1,
        "emb_s2": emb_s2,
    }
