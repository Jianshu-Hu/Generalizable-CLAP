import json
import random
from string import Template

# decompose the high-level language goal into low-level step language instruction.
def instruction_template(task_name, lang_level):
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
                f"The robot arm moves downward, aiming to grasp the $colors0 cup.",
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
    elif task_name == 'basketball_in_hoop':
        if lang_level == 1:
            data = []
            data.append([
                f"The robot arm descends toward the ball in preparation for grasping.",
                f"The arm lowers itself, getting closer to the ball.",
                f"The robot begins to move down, directing the gripper toward the ball.",
                f"The robotic arm approaches the ball by moving downward.",
                f"Lowering its arm, the robot carefully positions itself near the ball."
            ])
            data.append([
                "The gripper closes securely around the ball.",
                "The robot grips the ball with its gripper.",
                "The ball is firmly grasped by the robotic gripper.",
                "The robot clamps the ball with a precise grip.",
                "The gripper successfully captures the ball."
            ])
            data.append([
                "The robot lifts the ball upward after securing it.",
                "The gripper raises the ball off the surface.",
                "With a firm hold, the robot elevates the ball.",
                "The ball is lifted into the air by the robot arm.",
                "The robot arm raises the gripped ball from the table."
            ])
            data.append([
                "The robot moves the ball toward the hoop, aligns it, and lets it drop through.",
                "The arm carries the ball above the hoop and releases it accurately.",
                "The robot positions the ball above the hoop and drops it in.",
                "With precise movement, the robot aligns the ball over the hoop and releases it.",
                "The ball is maneuvered to the hoop’s position and dropped in by the gripper."
            ])
    elif task_name == 'close_box':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm moves to position its gripper over the box lid.",
                "The gripper is aligned precisely with the lid of the box.",
                "The robotic arm adjusts its position to match the orientation of the lid.",
                "The robot aligns its gripper directly above the box lid.",
                "The arm positions the gripper so it is ready to grasp the lid of the box."
            ])
            data.append([
                "The gripper securely grasps the lid of the box.",
                "The robot closes its gripper to grab the lid.",
                "The lid is firmly held by the robot’s gripper.",
                "The robot grips the lid of the box with precision.",
                "The robotic gripper locks onto the lid to prepare for closing."
            ])
            data.append([
                "The robot begins to rotate the lid, partially closing the box.",
                "The arm moves in a controlled motion to rotate the lid halfway shut.",
                "The robot performs an initial rotation of the lid to start closing the box.",
                "The lid is partially closed by a rotating action of the robotic arm.",
                "The robot carefully pivots the lid to bring the box closer to a closed position."
            ])
            data.append([
                "The robot slightly adjusts the lid further and then releases it by opening the gripper.",
                "The gripper finalizes a small motion to close the box more, then lets go of the lid.",
                "The robot arm nudges the lid closer to closing and opens the gripper to release it.",
                "With a gentle move, the lid is brought closer to closing, followed by gripper release.",
                "The gripper moves the lid a bit more before releasing it to fall naturally."
            ])
            data.append([
                "The robot arm pulls back, allowing the lid to close under its own weight.",
                "The arm retracts, leaving the lid to fall into place on its own.",
                "The robot finishes the task by moving away and letting the lid close itself.",
                "After releasing, the robotic arm backs off and lets the lid shut naturally.",
                "The robot withdraws its arm, allowing gravity to finish closing the lid."
            ])
    elif task_name == 'empty_dishwasher':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm positions its gripper in line with the dishwasher handle.",
                "The robotic arm moves to align the gripper with the handle on the dishwasher.",
                "The gripper is carefully aligned with the dishwasher handle.",
                "The robot adjusts its gripper to face the dishwasher handle directly.",
                "The arm maneuvers into place, lining up with the dishwasher handle."
            ])
            data.append([
                "The gripper firmly grasps the dishwasher handle.",
                "The robot closes its gripper around the handle.",
                "The handle is now securely held by the robotic gripper.",
                "The robot locks its grip onto the dishwasher handle.",
                "The gripper engages and grabs the handle of the dishwasher."
            ])
            data.append([
                "The robot pulls back on the handle, opening the dishwasher door.",
                "With a firm tug, the dishwasher door is opened by the robot.",
                "The robotic arm draws the handle outward to open the dishwasher.",
                "The dishwasher door opens as the arm pulls on the handle.",
                "The robot opens the dishwasher by pulling on the handle."
            ])
            data.append([
                "The gripper releases the handle and moves back a little.",
                "The robot eases its grip and lets go of the handle.",
                "After opening, the gripper releases the handle and retracts slightly.",
                "The handle is released as the gripper moves back.",
                "The robot retracts the gripper just enough to let go of the handle."
            ])
            data.append([
                "The robot arm moves around the door, positioning the gripper above it to push.",
                "The arm bypasses the door and raises the gripper to prepare for pushing.",
                "The gripper is moved over the door after avoiding it, ready to apply pressure.",
                "The robot navigates around the dishwasher door and lifts the gripper above it.",
                "The arm gets into position above the door, ready to push it down."
            ])
            data.append([
                "The robot presses the gripper against the door to open it further.",
                "With a pushing motion, the gripper continues opening the dishwasher door.",
                "The arm pushes the door wider using the gripper.",
                "The dishwasher door is fully opened by a forward push from the gripper.",
                "The robot completes the door opening by pushing it with the gripper."
            ])
            data.append([
                "The gripper is aligned with the rack inside the dishwasher.",
                "The robot moves its gripper into position with the dishwasher rack.",
                "The robotic arm adjusts to match the location of the rack.",
                "The gripper lines up with the front of the dishwasher rack.",
                "The robot arm targets the rack and aligns the gripper carefully."
            ])
            data.append([
                "The robot secures the rack by closing the gripper around it.",
                "The gripper locks onto the dishwasher rack.",
                "The rack is firmly held by the robotic gripper.",
                "The robot clamps the gripper on the rack inside the dishwasher.",
                "With precision, the gripper grabs hold of the rack."
            ])
            data.append([
                "The robot arm pulls the rack out of the dishwasher.",
                "The rack is slid outward by the robot's pulling motion.",
                "The robot smoothly draws the rack out from the dishwasher.",
                "The robotic arm extends backward, pulling the rack with it.",
                "The gripper brings the rack forward, pulling it from the dishwasher."
            ])
            data.append([
                "The gripper lets go of the rack and slightly moves back.",
                "The robot releases the rack and retracts the arm slightly.",
                "The rack is released and the robot arm pulls away a bit.",
                "The robot eases off the rack and withdraws slightly.",
                "The gripper disengages from the rack and retracts a little."
            ])
            data.append([
                "The gripper is positioned above the plate on the rack.",
                "The robot aligns the gripper to target the plate in the rack.",
                "The robotic arm moves to face the plate directly.",
                "The gripper is adjusted to line up with the plate.",
                "The robot positions its gripper right above the plate on the rack."
            ])
            data.append([
                "The gripper securely grasps the plate in the rack.",
                "The robot grabs hold of the plate with its gripper.",
                "The plate is held firmly by the robotic gripper.",
                "The robot closes the gripper around the plate.",
                "The robot locks onto the plate using its gripper."
            ])
            data.append([
                "The robot raises the plate from the rack and out of the dishwasher.",
                "The arm lifts the plate upward and away from the dishwasher.",
                "The gripper elevates the plate, removing it from the dishwasher.",
                "The robot gently pulls the plate up and out of the dishwasher.",
                "The robotic arm raises the plate, clearing it from the rack."
            ])
    elif task_name == 'meat_on_grill':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm descends toward the $meat on the table.",
                "The robotic arm moves downward, getting closer to the $meat.",
                "The arm lowers itself to approach the $meat.",
                "The robot begins moving down to reach the $meat.",
                "The robot arm drops gently as it nears the $meat."
            ])
            data.append([
                "The gripper securely grabs the $meat.",
                "The robot closes its gripper around the $meat.",
                "The gripper clasps the $meat with precision.",
                "The robot firmly holds onto the $meat using its gripper.",
                "The $meat is firmly grasped by the robotic gripper."
            ])
            data.append([
                "The gripper raises the $meat from the surface.",
                "The robot arm lifts the $meat upward.",
                "The $meat is elevated smoothly by the gripper.",
                "The robot picks up the $meat using its gripper.",
                "The arm gently lifts the $meat into the air."
            ])
            data.append([
                "The robot moves the $meat and positions it over the grill.",
                "The gripper shifts and carries the $meat above the grill.",
                "The robot relocates the $meat, holding it above the grill.",
                "The arm maneuvers the $meat over the grill with steady motion.",
                "The robot transfers the $meat to hover directly above the grill."
            ])
            data.append([
                "The arm lowers the $meat gently and lets go onto the grill.",
                "The robot carefully places the $meat on the grill by releasing it.",
                "The gripper drops the $meat on the grill after lowering it.",
                "The robot positions the $meat on the grill and opens the gripper.",
                "The $meat is lowered and released precisely onto the grill surface."
            ])
    elif task_name == 'place_wine_at_rack_location':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm descends and lines up the gripper with the neck of the wine bottle.",
                "The robotic arm lowers and aligns its gripper precisely with the wine bottle's neck.",
                "The arm moves downward, positioning the gripper at the neck of the wine bottle.",
                "The robot gently lowers its arm, targeting the neck of the wine bottle for alignment.",
                "The gripper is aligned with the bottle neck as the arm moves down toward it."
            ])
            data.append([
                "The robot gripper secures the wine bottle with a firm grip.",
                "The gripper carefully grabs hold of the wine bottle.",
                "The robot closes its gripper around the wine bottle.",
                "The wine bottle is grasped tightly by the robotic gripper.",
                "The gripper locks onto the wine bottle to prepare for lifting."
            ])
            data.append([
                "The gripper gently lifts the wine bottle off the surface.",
                "The robot raises the wine bottle slightly using its gripper.",
                "The arm lifts the bottle just enough.",
                "The gripper elevates the wine bottle a short distance.",
                "The wine bottle is slightly hoisted by the robotic arm."
            ])
            data.append([
                "The robot shifts the wine bottle to align its base with the $location of the rack.",
                "The gripper moves the wine bottle so the bottom lines up with the $location on the rack.",
                "The robot positions the wine bottle by aligning its bottom with the rack's $location.",
                "The gripper adjusts the wine bottle to match the $location of the rack.",
                "The robotic arm aligns the bottom of the bottle with the specified $location of the rack."
            ])
            data.append([
                "The robot places the wine bottle above the $location on the rack and lets it go.",
                "The bottle is positioned above the $location and released onto the rack.",
                "The gripper hovers over the $location before releasing the wine bottle into place.",
                "The robot carefully positions the bottle at the rack’s $location and releases it.",
                "The wine bottle is lowered above the $location and dropped gently into the rack slot."
            ])
    elif task_name == 'put_money_in_safe':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm lowers itself and positions the gripper aside the money.",
                "The robotic arm descends and aligns its gripper with the stack of money.",
                "The arm moves downward, aligning carefully with the money on the surface.",
                "The robot brings the gripper down, centering it aside the money.",
                "The robot arm drops down and adjusts to match the position of the money."
            ])
            data.append([
                "The gripper closes around the money and secures it.",
                "The robot gripper firmly grabs the money.",
                "The robot clamps onto the money using its gripper.",
                "The gripper catches hold of the money with precision.",
                "The robotic gripper holds the money tightly in place."
            ])
            data.append([
                "The gripper starts moving the money toward the safe.",
                "The robot repositions the money in preparation for placing it inside the safe.",
                "The gripper transports the money toward the direction of the safe.",
                "The robot begins to shift the money to prepare for depositing it into the safe.",
                "The money is moved by the gripper as it prepares to store it in the safe."
            ])
            data.append([
                "The robot guides the money to the entrance of the $location shelf.",
                "The gripper transports the money toward the front of the $location shelf.",
                "The money is carried to the opening of the $location shelf by the robot.",
                "The robot moves the money right in front of the $location shelf.",
                "The gripper positions the money at the entrance of the $location shelf."
            ])
            data.append([
                "The gripper places the money into the $location shelf and lets go.",
                "The robot delivers the money to the $location shelf and releases it.",
                "The gripper moves the money inside the $location shelf and opens to drop it.",
                "The money is set into the $location shelf and the gripper releases it.",
                "The robot positions the money in the $location shelf and gently drops it."
            ])
    elif task_name == 'reach_and_drag':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm descends, aligning its gripper with the stick.",
                "The arm lowers to bring the gripper into position above the stick.",
                "The robot moves its arm downward to line up with the stick.",
                "The gripper is guided downwards to align precisely with the stick.",
                "The robotic arm drops to align the gripper over the stick."
            ])
            data.append([
                "The robot gripper clamps onto the stick securely.",
                "The gripper closes around the stick to hold it in place.",
                "The robotic gripper grasps the stick firmly.",
                "The stick is captured by the gripper for manipulation.",
                "The robot secures the stick using its gripper."
            ])
            data.append([
                "The robot lifts the stick off the surface with its gripper.",
                "The stick is raised by the gripper into the air.",
                "The robot arm elevates the stick after grasping it.",
                "The gripper smoothly lifts the stick upward.",
                "The stick is hoisted by the robot’s gripper."
            ])
            data.append([
                "The robot moves the stick to a spot across from the $color target.",
                "The gripper carries the stick to the opposite side of the $color target.",
                "The stick is positioned at the location opposite the $color target.",
                "The robot relocates the stick to the side opposite the $color target.",
                "The gripper shifts the stick across from the $color target position."
            ])
            data.append([
                "The robot adjusts the stick’s angle to get ready for dragging the cube.",
                "The stick is rotated by the gripper in preparation for dragging.",
                "The robot twists the stick into a position to start moving the cube.",
                "The gripper rotates the stick, aligning it for dragging the cube.",
                "The robot pivots the stick, preparing it to shift the cube."
            ])
            data.append([
                "The robot uses the stick to pull the cube toward the $color target.",
                "The cube is dragged by the stick until it reaches the $color target.",
                "The robot maneuvers the stick to guide the cube onto the $color target.",
                "Using the stick, the gripper pulls the cube onto the $color target.",
                "The robot carefully pushes the cube with the stick onto the $color target."
            ])
    elif task_name == 'setup_chess_1':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm descends and positions itself over a remaining chess piece.",
                "The arm lowers, aligning precisely with one of the chess pieces left to place.",
                "The robotic arm moves downward to line up with a remaining piece.",
                "The robot brings its arm down to match the location of a unset chess piece.",
                "The arm moves into alignment with a unset chess piece after lowering."
            ])
            data.append([
                "The gripper securely grasps the chess piece.",
                "The robot grips the chess piece firmly with its gripper.",
                "The gripper closes around the piece, holding it tightly.",
                "The robot clamps onto the chess piece using its gripper.",
                "The robotic gripper takes hold of the chess piece."
            ])
            data.append([
                "The gripper lifts the chess piece off the surface.",
                "The robot raises the piece into the air using the gripper.",
                "The chess piece is elevated by the robot’s gripper.",
                "The robot smoothly lifts the chess piece after grasping it.",
                "The gripper hoists the chess piece above the board."
            ])
            data.append([
                "The gripper shifts the piece into position above its starting square.",
                "The robot moves the chess piece over to its original spot.",
                "The gripper carries the piece to hover above its initial location.",
                "The chess piece is transported to its correct board position.",
                "The robot guides the piece directly over its starting place on the board."
            ])
            data.append([
                "The gripper gently lowers the piece onto the board and lets go.",
                "The robot places the chess piece down and releases its grip.",
                "The gripper descends to set the piece in place and opens.",
                "The piece is lowered onto its square and released by the gripper.",
                "The robot arm sets the chess piece down and disengages the gripper."
            ])
    elif task_name == 'setup_chess_2':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm lowers and positions itself above a remaining chess piece.",
                "The robotic arm descends to align with one of the unplaced pieces.",
                "The arm moves downward, targeting a unplaced chess piece for placement.",
                "The robot adjusts its arm downward to align with a remaining piece.",
                "The robotic arm drops and centers itself over a remaining chess piece."
            ])
            data.append([
                "The gripper clamps onto the chess piece securely.",
                "The robot grips the chess piece with precision.",
                "The gripper carefully closes around the chess piece.",
                "The robot uses its gripper to seize the chess piece.",
                "The robotic gripper takes hold of the chess piece firmly."
            ])
            data.append([
                "The gripper lifts the chess piece into the air.",
                "The robot raises the piece off the surface.",
                "The chess piece is elevated by the robot’s gripper.",
                "The gripper hoists the chess piece upward.",
                "The robot lifts the chess piece using its gripper."
            ])
            data.append([
                "The robot moves the piece over to its starting square.",
                "The gripper shifts the piece above its intended position.",
                "The chess piece is carried over its designated board location.",
                "The robot guides the piece to hover over its initial spot.",
                "The gripper transports the piece to its original board square."
            ])
            data.append([
                "The gripper places the chess piece down and opens to release it.",
                "The robot lowers and drops the piece onto the board gently.",
                "The gripper sets the piece in place and lets go.",
                "The robotic gripper descends and frees the chess piece.",
                "The piece is positioned on the board and released by the gripper."
            ])
            data.append([
                "The arm shifts to align the gripper with the next available piece.",
                "The robot moves the gripper to position it above another unplaced chess piece.",
                "The robotic arm redirects the gripper toward a new remaining piece.",
                "The arm repositions itself to line up with the next unplaced piece.",
                "The gripper is moved by the arm to align with a different unplaced chess piece."
            ])
            data.append([
                "The gripper locks onto the chess piece once again.",
                "The robot clamps the gripper around the new chess piece.",
                "The gripper seizes another piece for placement.",
                "The robot grasps the chess piece with its gripper.",
                "The robotic gripper closes around the chess piece."
            ])
            data.append([
                "The gripper lifts the chess piece off the board.",
                "The robot raises the newly grasped piece upward.",
                "The gripper elevates the chess piece for placement.",
                "The robot lifts the piece in preparation for movement.",
                "The chess piece is smoothly raised by the gripper."
            ])
            data.append([
                "The gripper transports the piece to hover over its original square.",
                "The robot moves the piece above its starting location.",
                "The chess piece is carried into position over its board square.",
                "The gripper aligns the piece above its designated starting place.",
                "The robotic gripper guides the piece into position above the board."
            ])
            data.append([
                "The robot gently places the piece on the board and releases it.",
                "The gripper lowers the piece into position and opens.",
                "The robot finishes the move by setting the chess piece down.",
                "The chess piece is released onto the board by the gripper.",
                "The robotic gripper places and lets go of the chess piece."
            ])
    elif task_name == 'setup_chess_3':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm lowers and positions itself over a remaining chess piece.",
                "The robotic arm descends to align with a remaining chess piece.",
                "The arm moves downward, centering itself above a remaining chess piece.",
                "The robot carefully lowers its arm to line up with a remaining piece.",
                "The robotic arm drops into position over an unplaced chess piece."
            ])
            data.append([
                "The gripper closes around the chess piece securely.",
                "The robot grasps the chess piece using its gripper.",
                "The gripper carefully holds the chess piece in place.",
                "The robotic gripper seizes the chess piece gently.",
                "The robot’s gripper grips the chess piece firmly."
            ])
            data.append([
                "The gripper raises the chess piece from the surface.",
                "The robot lifts the piece into the air with its gripper.",
                "The chess piece is elevated by the robot’s gripper.",
                "The gripper smoothly hoists the chess piece.",
                "The robot raises the chess piece off the board."
            ])
            data.append([
                "The robot carries the chess piece above its intended square.",
                "The gripper shifts the piece to hover over its starting position.",
                "The chess piece is moved into place over its initial board location.",
                "The robot aligns the piece above its original square.",
                "The gripper guides the piece toward its initial setup location."
            ])
            data.append([
                "The robot sets the chess piece onto the board and lets go.",
                "The gripper lowers and drops the chess piece into position.",
                "The chess piece is gently placed and released on the board.",
                "The robot finishes this step by placing and releasing the piece.",
                "The robotic gripper carefully places the chess piece and opens."
            ])
            data.append([
                "The robot arm shifts to target the next available chess piece.",
                "The gripper is moved to align with a different unplaced piece.",
                "The arm repositions itself over another unset chess piece.",
                "The robot moves to line up with another remaining chess piece.",
                "The gripper is guided to the next remaining chess piece."
            ])
            data.append([
                "The gripper takes hold of the chess piece.",
                "The robot grabs another chess piece with its gripper.",
                "The robotic gripper secures the chess piece.",
                "The gripper clasps the new chess piece firmly.",
                "The robot closes its gripper around the next piece."
            ])
            data.append([
                "The chess piece is lifted by the gripper.",
                "The robot raises the piece off the surface.",
                "The gripper elevates the chess piece upward.",
                "The robotic gripper lifts the piece gently.",
                "The gripper hoists the piece into the air."
            ])
            data.append([
                "The robot moves the piece to hover above its starting square.",
                "The chess piece is guided over its designated location.",
                "The gripper transports the piece above its setup position.",
                "The robot aligns the piece with its intended board square.",
                "The gripper shifts the piece into desired initial position over the board."
            ])
            data.append([
                "The robot places and releases the piece onto the board.",
                "The gripper lowers and sets the piece in place.",
                "The chess piece is carefully placed and freed.",
                "The robotic gripper puts down the piece and lets go.",
                "The piece is positioned and released by the gripper."
            ])
            data.append([
                "The robotic arm realigns with the next available chess piece.",
                "The gripper moves to hover above a different remaining chess piece.",
                "The arm adjusts its position to a new unplaced piece.",
                "The robot directs the gripper toward another unset chess piece.",
                "The gripper is moved to the location of a remaining piece."
            ])
            data.append([
                "The gripper clasps the chess piece securely.",
                "The robot grips another chess piece.",
                "The robotic gripper seizes the chess piece again.",
                "The gripper closes around the third chess piece.",
                "The robot picks up the chess piece with its gripper."
            ])
            data.append([
                "The gripper elevates the piece away from the board.",
                "The chess piece is lifted into the air by the robot.",
                "The robot raises the piece using its gripper.",
                "The gripper smoothly lifts the chess piece.",
                "The piece is hoisted upward from the surface."
            ])
            data.append([
                "The robot moves the chess piece above its proper board square.",
                "The gripper positions the piece over its original location.",
                "The chess piece is guided to hover above its destination.",
                "The robot shifts the piece to its intended board square.",
                "The gripper aligns the chess piece above its starting point."
            ])
            data.append([
                "The robot places the piece down and releases it.",
                "The gripper descends and frees the chess piece.",
                "The piece is positioned onto the board and let go.",
                "The robotic arm sets the chess piece into place.",
                "The gripper carefully drops and releases the piece."
            ])
    elif task_name == 'slide_block_to_target':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm lowers and positions the gripper on the side of the block opposite the target.",
                "The robot moves its gripper to the far side of the block, away from the target.",
                "The arm comes down and places the gripper on the reverse side of the block from the target.",
                "The robotic arm descends and aligns the gripper behind the block relative to the target.",
                "The gripper is moved downward and placed opposite the target side of the block."
            ])
            data.append([
                "The gripper pushes the block forward until it reaches the target.",
                "The robot applies pressure with the gripper to slide the block toward the target.",
                "The block is pushed to the target location by the gripper.",
                "The robot gripper steadily moves the block in the direction of the target.",
                "The gripper pushes the block across the surface to the designated target."
            ])
    elif task_name == 'turn_oven_on':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm lowers and positions the gripper in line with the oven's switch.",
                "The robotic arm moves downward, aligning the gripper precisely with the oven switch.",
                "The arm descends and adjusts the gripper to match the position of the oven's control switch.",
                "The robot brings the gripper down and lines it up with the switch on the oven.",
                "The gripper is moved downward by the robot arm and aligned with the oven's switch."
            ])
            data.append([
                "The gripper securely grips the oven's switch.",
                "The robot gripper clamps onto the switch of the oven.",
                "The gripper closes around the oven's control switch.",
                "The robotic gripper grabs the switch on the oven.",
                "The gripper holds onto the oven switch firmly."
            ])
            data.append([
                "The robot rotates its gripper, turning the switch to power on the oven.",
                "The arm twists the gripper, causing the oven's switch to rotate and turn on.",
                "The gripper is rotated by the robot arm, switching the oven to the on position.",
                "The robot performs a rotation with the gripper to activate the oven via the switch.",
                "The robot turns the oven on by rotating the gripper and twisting the switch."
            ])
    elif task_name == 'close_laptop_lid':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm lowers and grips the lid of the laptop.",
                "The robotic arm descends and takes hold of the laptop lid.",
                "The robot arm moves down to grasp the top of the laptop.",
                "The gripper reaches downward and clasps the lid of the laptop.",
                "The robot lowers its arm and securely grabs the laptop’s lid."
            ])
            data.append([
                "The robot arm begins to close the laptop, stopping just before it's fully shut.",
                "The arm slowly pushes the lid down, nearly closing the laptop.",
                "The robot moves the lid close to the closed position, but not all the way.",
                "The arm lowers the lid to a nearly closed position.",
                "The robot carefully brings the laptop lid down, leaving it slightly open."
            ])
            data.append([
                "The robot nudges the lid further, reducing the gap slightly.",
                "The arm moves to close the laptop a bit more.",
                "The robot gently pushes the lid down a little further.",
                "The robot applies a bit more pressure to lower the lid further.",
                "The gripper advances the lid closer to a fully closed position."
            ])
            data.append([
                "The robot releases its grip on the lid and pulls the gripper back.",
                "The gripper lets go of the laptop lid and the arm retracts.",
                "The robot opens the gripper and moves its arm away from the laptop.",
                "The robot disengages the gripper and moves it away from the laptop.",
                "The gripper releases the lid, and the robot arm retreats."
            ])
    elif task_name == 'scoop_with_spatula':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm lowers toward the handle of the spatula.",
                "The robotic arm descends to reach the spatula’s handle.",
                "The arm moves downward, aiming for the handle of the spatula.",
                "The robot positions its arm near the handle of the spatula.",
                "The robot moves its arm down to approach the spatula’s handle."
            ])
            data.append([
                "The robot grips the handle of the spatula firmly.",
                "The gripper closes around the spatula's handle.",
                "The robot arm secures the handle of the spatula.",
                "The robot firmly grasps the handle with its gripper.",
                "The gripper takes hold of the spatula’s handle."
            ])
            data.append([
                "The robot guides the spatula beneath the cube to scoop it.",
                "The robot arm maneuvers the spatula to collect the cube.",
                "The spatula is positioned by the robot to scoop the cube.",
                "The robot moves the spatula forward to slide under the cube.",
                "The arm directs the spatula to scoop up the cube from the surface."
            ])
            data.append([
                "The robot raises the spatula to lift the cube.",
                "The gripper lifts the spatula, bringing the cube up with it.",
                "The robot elevates the spatula, carrying the cube.",
                "The spatula is raised by the robot, holding the cube.",
                "The robot arm lifts the spatula, successfully scooping the cube."
            ])
    elif task_name == 'get_ice_from_fridge':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm lowers itself toward the center of the cup.",
                "The robotic arm moves downward, approaching the cup’s center.",
                "The arm descends, aiming for the middle section of the cup.",
                "The robot aligns its gripper with the cup’s center while moving down.",
                "The arm drops closer to the central part of the cup."
            ])
            data.append([
                "The robot grips the cup securely by its body, avoiding the rim.",
                "The gripper grabs the middle section of the cup instead of the rim.",
                "The robot holds the cup firmly by its body area.",
                "The robotic arm clasps the cup’s body.",
                "The robot grasps the side of the cup below the rim."
            ])
            data.append([
                "The robot lifts the cup gently off the surface.",
                "The arm raises the cup into the air.",
                "The robot hoists the cup after grasping it.",
                "The robotic arm elevates the cup upward.",
                "The gripper lifts the cup away from its resting position."
            ])
            data.append([
                "The robot brings the cup closer to the fridge’s ice dispenser.",
                "The robotic arm shifts the cup toward the ice outlet.",
                "The arm moves the cup in the direction of the fridge’s dispenser.",
                "The robot aligns the cup just in front of the ice outlet.",
                "The cup is transported closer to where the ice is dispensed."
            ])
            data.append([
                "The robot presses the cup against the ice outlet to start dispensing.",
                "The robotic arm pushes the cup into the dispenser to collect ice.",
                "The cup is moved forward to activate the ice mechanism on the fridge.",
                "The gripper uses the cup to press the outlet and retrieve ice.",
                "The arm pushes the cup against the dispenser to release ice into it."
            ])
    elif task_name == 'straighten_rope':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm descends to reach one end of the rope.",
                "The arm lowers itself to get close to one side of the rope.",
                "The robotic arm moves downward, aiming to grasp one end of the rope.",
                "The robot positions the gripper above one side of the rope and moves down.",
                "The arm drops toward one end of the rope to prepare for grasping."
            ])
            data.append([
                "The robot pulls the rope’s end toward the designated spot.",
                "The arm moves the grasped side of the rope into the target region.",
                "The robotic arm carries one end of the rope to the intended location.",
                "The gripper drags the rope’s side to the target zone.",
                "The robot shifts the held rope end toward the desired position."
            ])
            data.append([
                "The arm slightly raises the gripper.",
                "The robot lifts the gripper a small distance upward.",
                "The gripper is gently elevated from its current position.",
                "The robotic arm adjusts its height by lifting slightly.",
                "The robot performs a small upward movement with the gripper."
            ])
            data.append([
                "The robot moves its gripper toward the opposite end of the rope.",
                "The arm shifts position to approach the other side of the rope.",
                "The robotic arm travels closer to the remaining rope end.",
                "The gripper glides toward the rope’s other side.",
                "The robot navigates its gripper near the second end of the rope."
            ])
            data.append([
                "The robot grabs the opposite end of the rope.",
                "The gripper secures the second side of the rope.",
                "The arm closes its gripper around the other rope end.",
                "The robot carefully grasps the remaining side of the rope.",
                "The robotic arm captures the other end of the rope."
            ])
            data.append([
                "The robot shifts this side of the rope toward the target location.",
                "The arm moves the newly grasped rope end to the intended spot.",
                "The robotic arm guides the rope’s second side to the target zone.",
                "The gripper drags the opposite end of the rope into the designated area.",
                "The robot carries the second rope side to the desired position."
            ])
    else:
        raise ValueError('not implemented')

    return data

if __name__ == '__main__':
    lang_level = 1
    data_name = f'level_{lang_level}_step_instructions.jsonl'
    data = {}
    for task_name in ['stack_cups', 'insert_onto_square_peg', 'open_drawer', 'basketball_in_hoop', 'close_box',
                      'empty_dishwasher', 'meat_on_grill', 'place_wine_at_rack_location', 'put_money_in_safe',
                      'reach_and_drag', 'setup_chess_1', 'setup_chess_2', 'setup_chess_3', 'slide_block_to_target',
                      'turn_oven_on', 'close_laptop_lid', 'scoop_with_spatula', 'get_ice_from_fridge',
                      'straighten_rope']:
        data[task_name] = instruction_template(task_name, lang_level)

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