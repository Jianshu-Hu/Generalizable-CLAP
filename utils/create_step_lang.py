import json
import random
from string import Template

# decompose the high-level language goal into low-level step language instruction.
def low_level_instruction(task_name, lang_level):
    if task_name == 'stack_cups':
        if lang_level == 1:
            data = []
            # data.append([f"The robot arm begins its downward movement, positioning itself to grasp the $colors0 cup.",
            #              f"The robot arm's gripper grasps the $colors0 cup firmly.",
            #              f"The arm lifts the $colors0 cup above the table.",
            #              f"The robot arm shifts the $colors0 cup, aligning it above the $colors2 cup.",
            #              f"The arm lowers the $colors0 cup, releasing it to stack perfectly on top.",
            #              f"The robot arm retracts and adjusts its position, preparing to grab the $colors1 cup.",
            #              f"The robot arm approaches and grasps the $colors1 cup with its gripper.",
            #              f"The arm lifts the $colors1 cup away from the surface.",
            #              f"The robot arm aligns the $colors1 cup above the $colors2 cups.",
            #              f"The arm lowers the $colors1 cup onto the stack, releasing it and completing the stacking task."])
            data.append([
                f"The robot arm moves downward, aiming to grasp the $color0 cup.",
                f"The robotic arm descends toward the $colors0 cup, preparing to pick it up.",
                f"Lowering smoothly, the robot targets the $colors0 cup for pickup.",
                f"The arm begins its descent to approach the $colors0 cup.",
                f"With precision, the robot lowers its arm toward the $colors0 cup."
            ])
            data.append([
                f"The gripper closes around the $colors0 cup, securing it.",
                f"The robot’s gripper clasps the $colors0 cup with a firm hold.",
                f"The arm grips the $colors0 cup tightly.",
                f"The robot successfully grabs the $colors0 cup.",
                f"With a steady grip, the arm secures the $colors0 cup."
            ])
            data.append([
                f"The robot arm raises the $colors0 cup off the table.",
                f"The $colors0 cup is lifted into the air.",
                f"The arm elevates the $colors0 cup with care.",
                f"The robot smoothly lifts the $colors0 cup.",
                f"The $colors0 cup is brought upward by the robot arm."
            ])
            data.append([
                f"The arm moves the $colors0 cup above the $colors2 cup.",
                f"The robot aligns the $colors0 cup directly over the $colors2 cup.",
                f"The $colors0 cup is positioned precisely above the $colors2 cup.",
                f"The robotic arm shifts the $colors0 cup into stacking position above the $colors2 cup.",
                f"The arm navigates the $colors0 cup to hover over the $colors2 cup."
            ])
            data.append([
                f"The robot carefully lowers the $colors0 cup onto the $colors2 cup.",
                f"The arm releases the $colors0 cup onto the stack.",
                f"The $colors0 cup is placed on top of the $colors2 cup with precision.",
                f"The robotic gripper opens, leaving the $colors0 cup perfectly stacked.",
                f"The robot finishes placing the $colors0 cup onto the $colors2 cup."
            ])
            data.append([
                f"The robot arm retracts and realigns to target the $colors1 cup.",
                f"The arm returns close to the $colors1 cup, readying for the next action.",
                f"The robot repositions itself in preparation to grab the $colors1 cup.",
                f"The robotic arm adjusts its pose, setting up for grabbing the $colors1 cup.",
                f"The robot completes its previous move and prepares to handle the $colors1 cup."
            ])
            data.append([
                f"The gripper closes around the $colors1 cup.",
                f"The robot reaches out and secures the $colors1 cup.",
                f"The $colors1 cup is grasped tightly by the robot.",
                f"The robot arm clasps the $colors1 cup.",
                f"The $colors1 cup is successfully grabbed."
            ])
            data.append([
                f"The robot lifts the $colors1 cup from the surface.",
                f"The $colors1 cup is raised into position.",
                f"The robot arm elevates the $colors1 cup smoothly.",
                f"The $colors1 cup is picked up and held in the air.",
                f"The robot carefully lifts the $colors1 cup away from the table."
            ]
            )
            data.append([
                f"The robot positions the $colors1 cup above the stacked cups.",
                f"The $colors1 cup is brought into alignment with the top of the stack.",
                f"The arm hovers the $colors1 cup directly over the $colors2 stack.",
                f"The robot prepares to stack by aligning the $colors1 cup.",
                f"The $colors1 cup is centered over the $colors2 cups."
            ])
            data.append([
                f"The robot lowers the $colors1 cup onto the stack.",
                f"The $colors1 cup is placed gently on top of the existing stack.",
                f"The robot finish the stacking by release the $colors1 cup.",
                f"The $colors1 cup is added to the stack with precision.",
                f"The robot sets the $colors1 cup on top of the $colors2 cup."
            ])
        elif lang_level == 2:
            data = [[f"The robot arm grasps the $colors0 cup."],
                     [f"The robot arm grasps the $colors0 cup."],
                     [f"The arm stack the $colors0 cup onto the $colors2 cup."],
                     [f"The arm stack the $colors0 cup onto the $colors2 cup."],
                     [f"The arm stack the $colors0 cup onto the $colors2 cup."],
                     [f"The robot arm grasps the $colors1 cup."],
                     [f"The robot arm grasps the $colors1 cup."],
                     [f"The arm stack the $colors1 cup onto the $colors2 cup."],
                     [f"The arm stack the $colors1 cup onto the $colors2 cup."],
                     [f"The arm stack the $colors1 cup onto the $colors2 cup."]]
        elif lang_level == 3:
            data = [[f"The arm stack the $colors0 cup onto the $colors2 cup."],
                    [f"The arm stack the $colors0 cup onto the $colors2 cup."],
                    [f"The arm stack the $colors0 cup onto the $colors2 cup."],
                    [f"The arm stack the $colors0 cup onto the $colors2 cup."],
                    [f"The arm stack the $colors0 cup onto the $colors2 cup."],
                    [f"The arm stack the $colors1 cup onto the $colors2 cup."],
                    [f"The arm stack the $colors1 cup onto the $colors2 cup."],
                    [f"The arm stack the $colors1 cup onto the $colors2 cup."],
                    [f"The arm stack the $colors1 cup onto the $colors2 cup."],
                    [f"The arm stack the $colors1 cup onto the $colors2 cup."]]
    elif task_name == 'stack_four_cups':
        if lang_level == 1:
            data = [
                [f"The robot arm begins its downward movement, positioning itself to grasp the $colors0 cup."],
                [f"The robot arm's gripper grasps the $colors0 cup firmly."],
                [f"The arm lifts the $colors0 cup above the table."],
                [f"The robot arm shifts the $colors0 cup, aligning it above the $colors3 cup."],
                [f"The arm lowers the $colors0 cup, releasing it to stack perfectly on top."],
                [f"The robot arm retracts and adjusts its position, preparing to grab the $colors1 cup."],
                [f"The robot arm approaches and grasps the $colors1 cup with its gripper."],
                [f"The arm lifts the $colors1 cup away from the surface."],
                [f"The robot arm aligns the $colors1 cup above the $colors3 cups."],
                [f"The arm lowers the $colors1 cup, releasing it to stack perfectly on top."],
                [f"The robot arm retracts and adjusts its position, preparing to grab the $colors2 cup."],
                [f"The robot arm approaches and grasps the $colors2 cup with its gripper."],
                [f"The arm lifts the $colors2 cup away from the surface."],
                [f"The robot arm aligns the $colors2 cup above the $colors3 cups."],
                [f"The arm lowers the $colors2 cup onto the stack, releasing it and completing the stacking task."]
            ]
        elif lang_level == 2:
            data = [[f"The robot arm grasps the $colors0 cup."],
                             [f"The robot arm grasps the $colors0 cup."],
                             [f"The arm stack the $colors0 cup onto the $colors3 cup."],
                             [f"The arm stack the $colors0 cup onto the $colors3 cup."],
                             [f"The arm stack the $colors0 cup onto the $colors3 cup."],
                             [f"The robot arm grasps the $colors1 cup."],
                             [f"The robot arm grasps the $colors1 cup."],
                             [f"The arm stack the $colors1 cup onto the $colors3 cup."],
                             [f"The arm stack the $colors1 cup onto the $colors3 cup."],
                             [f"The arm stack the $colors1 cup onto the $colors3 cup."],
                             [f"The robot arm grasps the $colors2 cup."],
                             [f"The robot arm grasps the $colors2 cup."],
                             [f"The arm stack the $colors2 cup onto the $colors3 cup."],
                             [f"The arm stack the $colors2 cup onto the $colors3 cup."],
                             [f"The arm stack the $colors2 cup onto the $colors3 cup."]
                             ]
    elif task_name == 'insert_onto_square_peg':
        if lang_level == 1:
            # lang_instruct = [f"The robot arm begins to lower itself towards the ring on the table.",
            #                  f"The robot arm descends further to grasp the ring on the table.",
            #                  f"The robot arm lifts the ring off the table.",
            #                  f"The robot arm moves the ring to align with the $color spoke",
            #                  f"The robot arm lowers carefully while adjusting its angle to place the ring onto the $color spoke, then release the ring."]
            data = []
            data.append([
                "The robotic arm starts descending toward the ring on the table.",
                "The arm initiates its downward motion to approach the ring.",
                "The robot carefully begins to move toward the ring's position.",
                "Lowering steadily, the robot approaches the ring resting on the table.",
                "The arm moves downward in preparation to pick up the ring."
            ])
            data.append([
                "The robot lowers further to get a firm grasp on the ring.",
                "The robotic gripper continues its descent and grasp the ring.",
                "The arm moves down with precision to grab the ring.",
                "The gripper approaches and prepares to pick up the ring from the surface.",
                "The robot reaches the ring and secures it in its grasp."
            ])
            data.append([
                "The ring is lifted smoothly from the table surface.",
                "The robotic arm raises the ring into the air.",
                "The robot carefully lifts the ring off the table.",
                "With a gentle motion, the ring is elevated above the surface.",
                "The robot pulls the ring upward, freeing it from the table."
            ])
            data.append([
                f"The robot shifts the ring, lining it up with the $color spoke.",
                f"The arm maneuvers the ring into alignment above the $color spoke.",
                f"The ring is positioned directly over the $color spoke.",
                f"The robot adjusts its grip and brings the ring over the $color peg.",
                f"The robot carefully aligns the ring with the tip of the $color spoke."
            ])
            data.append([
                f"The robot slowly lowers the ring onto the $color spoke, adjusting its angle for accuracy.",
                f"The arm tilts slightly while lowering the ring, ensuring it slides onto the $color peg smoothly.",
                f"Carefully, the robot guides the ring down onto the $color spoke and releases it.",
                f"The robot places the ring onto the $color peg with a precise motion and then lets go.",
                f"The arm completes the task by placing and releasing the ring on the $color spoke."
            ])
    elif task_name == 'open_drawer':
        if lang_level == 1:
            # lang_instruct = [f"The robot arm begins to lower itself to align the gripper with the $option handle of the drawer.",
            #                  f"The robot arm grasp the $option handle of the drawer.",
            #                  f"The robot arm pull the handle to open the drawer."]
            data = []
            data.append([
                f"The robot arm lowers itself to align with the $option handle of the drawer.",
                f"The arm descends, adjusting its position to match the location of the $option handle.",
                f"The robotic arm moves downward, preparing to grasp the drawer's $option handle.",
                f"The arm carefully aligns its gripper with the drawer’s $option handle.",
                f"The robot begins its approach, lowering to line up with the $option drawer handle."
            ])
            data.append([
                f"The robot arm grasps the drawer's $option handle firmly.",
                f"The gripper secures the $option handle of the drawer.",
                f"The robot reaches the $option handle and closes its gripper around it.",
                f"The arm firmly takes hold of the drawer's $option handle.",
                f"The robot grips the $option handle with precision."
            ])
            data.append([
                "The robot pulls the handle back, smoothly opening the drawer.",
                "The drawer begins to open as the robot arm applies pulling force on the handle.",
                "The arm draws the handle outward, causing the drawer to slide open.",
                "With a steady motion, the robot opens the drawer by pulling on the handle.",
                "The robot arm successfully pulls the handle, revealing the drawer's contents."
            ])
    else:
        raise ValueError('not implemented')

    return data

if __name__ == '__main__':
    lang_level = 1
    data_name = f'level_{lang_level}_step_instructions.jsonl'
    data = {}
    for task_name in ['stack_cups', 'insert_onto_square_peg', 'open_drawer']:
        data[task_name] = low_level_instruction(task_name, lang_level)

    with open(data_name, "w") as f:
        for key, value in data.items():
            f.write(json.dumps({key: value}) + "\n")

    # test using the created template
    # combined_dict = {}
    # with open(data_name, "r") as f:
    #     for line in f:
    #         entry = json.loads(line)
    #         combined_dict.update(entry)
    # print(combined_dict)
    #
    # colors = ['red', 'orange', 'blue']
    # task_name = 'stack_cups'
    # low_level_instructions = []
    # for step in range(len(combined_dict[task_name])):
    #     all_step_variations = combined_dict[task_name][step]
    #     low_level_instructions.append(Template(random.choice(all_step_variations)).safe_substitute(colors0=colors[0], colors1=colors[1], colors2=colors[2]))
    # print(low_level_instructions)