# from https://github.com/NVlabs/RVT/blob/master/rvt/utils/rvt_utils.py
import torch

RLBENCH_TASKS = [
    "put_item_in_drawer",
    "reach_and_drag",
    "turn_tap",
    "slide_block_to_color_target",
    "open_drawer",
    "put_groceries_in_cupboard",
    "place_shape_in_shape_sorter",
    "put_money_in_safe",
    "push_buttons",
    "close_jar",
    "stack_blocks",
    "place_cups",
    "place_wine_at_rack_location",
    "light_bulb_in",
    "sweep_to_dustpan_of_size",
    "insert_onto_square_peg",
    "meat_off_grill",
    "stack_cups",
]

# colosseum tasks
COLOSSEUM_RLBENCH_TASKS = [
    "basketball_in_hoop",
    "close_box",
    "close_laptop_lid",
    "empty_dishwasher",
    "get_ice_from_fridge",
    "hockey",
    "meat_on_grill",
    "move_hanger",
    "wipe_desk",
    "open_drawer",
    "slide_block_to_target",
    "reach_and_drag",
    "put_money_in_safe",
    "place_wine_at_rack_location",
    "insert_onto_square_peg",
    "stack_cups",
    "turn_oven_on",
    "straighten_rope",
    "setup_chess",
    "scoop_with_spatula",
]

GEMBENCH_TASKS = [
    "push_button+0",
    "push_button+3",
    "push_button+4",
    "close_fridge+0",
    "close_laptop_lid+0",
    "close_microwave+0",
    "open_door+0",
    "open_box+0",
    "open_drawer+0",
    "open_drawer+2",
    "pick_and_lift+0",
    "pick_and_lift+2",
    "pick_and_lift+7",
    "pick_up_cup+8",
    "pick_up_cup+9",
    "pick_up_cup+11",
    "stack_blocks+30",
    "stack_blocks+36",
    "stack_blocks+39",
    "put_groceries_in_cupboard+0",
    "put_groceries_in_cupboard+3",
    "put_money_in_safe+0",
    "put_money_in_safe+1",
    "slide_block_to_color_target+0",
    "slide_block_to_color_target+1",
    "reach_and_drag+14",
    "reach_and_drag+18",
    "close_jar+15",
    "close_jar+16",
    "light_bulb_in+17",
    "light_bulb_in+19"
]

GEMBENCH_TASKS_L2 = [
  "push_button+13",
  "push_button+15",
  "push_button+17",
  "pick_and_lift+14",
  "pick_and_lift+16",
  "pick_and_lift+18",
  "pick_up_cup+10",
  "pick_up_cup+12",
  "pick_up_cup+13",
  "stack_blocks+24",
  "stack_blocks+27",
  "stack_blocks+33",
  "slide_block_to_color_target+2",
  "slide_block_to_color_target+3",
  "reach_and_drag+5",
  "reach_and_drag+7",
  "put_cube_in_safe+0",
  "close_jar+3",
  "close_jar+4",
  "light_bulb_in+1",
  "light_bulb_in+2",
  "lamp_on+0",
  "pick_and_lift_cylinder+0",
  "pick_and_lift_star+0",
  "pick_and_lift_moon+0",
  "pick_and_lift_toy+0",
  "put_groceries_in_cupboard+7",
  "put_groceries_in_cupboard+8"
]

GEMBENCH_TASKS_L3 = [
  "open_drawer_long+0",
  "open_drawer_long+1",
  "open_drawer_long+2",
  "open_drawer_long+3",
  "close_fridge2+0",
  "close_laptop_lid2+0",
  "close_microwave2+0",
  "open_door2+0",
  "open_box2+0",
  "open_drawer2+0",
  "open_drawer3+0",
  "close_door+0",
  "close_box+0",
  "toilet_seat_up+0",
  "open_fridge+0",
  "open_laptop_lid+0",
  "open_microwave+0",
  "put_money_in_safe+2",
  "open_drawer+1",
  "close_drawer+0",
  "close_grill+0"
]

GEMBENCH_TASKS_L4 = [
  "push_buttons4+1",
  "push_buttons4+2",
  "push_buttons4+3",
  "take_shoes_out_of_box+0",
  "put_items_in_drawer+0",
  "put_items_in_drawer+2",
  "put_items_in_drawer+4",
  "tower4+1",
  "tower4+3",
  "stack_cups+0",
  "stack_cups+3",
  "put_all_groceries_in_cupboard+0"
]

def get_pc_img_feat(obs, pcd, bounds=None):
    """
    preprocess the data in the peract to our framework
    """
    # obs, pcd = peract_utils._preprocess_inputs(batch)
    bs = obs[0][0].shape[0]
    # concatenating the points from all the cameras
    # (bs, num_points, 3)
    pc = torch.cat([p.permute(0, 2, 3, 1).reshape(bs, -1, 3) for p in pcd], 1)
    _img_feat = [o[0] for o in obs]
    img_dim = _img_feat[0].shape[1]
    # (bs, num_points, 3)
    img_feat = torch.cat(
        [p.permute(0, 2, 3, 1).reshape(bs, -1, img_dim) for p in _img_feat], 1
    )

    img_feat = (img_feat + 1) / 2

    # x_min, y_min, z_min, x_max, y_max, z_max = bounds
    # inv_pnt = (
    #     (pc[:, :, 0] < x_min)
    #     | (pc[:, :, 0] > x_max)
    #     | (pc[:, :, 1] < y_min)
    #     | (pc[:, :, 1] > y_max)
    #     | (pc[:, :, 2] < z_min)
    #     | (pc[:, :, 2] > z_max)
    # )

    # # TODO: move from a list to a better batched version
    # pc = [pc[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]
    # img_feat = [img_feat[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]

    return pc, img_feat

def move_pc_in_bound(pc, img_feat, bounds, no_op=False):
    """
    :param no_op: no operation
    """
    if no_op:
        return pc, img_feat

    x_min, y_min, z_min, x_max, y_max, z_max = bounds
    inv_pnt = (
        (pc[:, :, 0] < x_min)
        | (pc[:, :, 0] > x_max)
        | (pc[:, :, 1] < y_min)
        | (pc[:, :, 1] > y_max)
        | (pc[:, :, 2] < z_min)
        | (pc[:, :, 2] > z_max)
        | torch.isnan(pc[:, :, 0])
        | torch.isnan(pc[:, :, 1])
        | torch.isnan(pc[:, :, 2])
    )

    # TODO: move from a list to a better batched version
    pc = [pc[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]
    img_feat = [img_feat[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]
    return pc, img_feat