import json
import random
from string import Template
import re

# decompose the high-level language goal into low-level step language instruction.
def instruction_template(task_name, lang_level):
    data = []
    if task_name == 'stack_cups':
        if lang_level == 1:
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
                f"The gripper grasps the edge of the $colors0 cup.",
                f"The robot’s gripper clasps the edge of the $colors0 cup.",
                f"The arm grips the edge of the $colors0 cup tightly.",
                f"The robot successfully grabs the edge of the $colors0 cup.",
                f"With a steady grip, the arm secures the edge of the $colors0 cup."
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
                f"The arm releases the $colors0 cup onto the $colors2 cup.",
                f"The $colors0 cup is placed on top of the $colors2 cup with precision.",
                f"The robotic gripper opens, leaving the $colors0 cup perfectly stacked on $colors2 cup.",
                f"The robot lowers the gripper to place the $colors0 cup onto the $colors2 cup."
            ])
            data.append([
                f"The robot arm retracts and realigns to target the $colors1 cup.",
                f"The arm returns close to the $colors1 cup, readying for the next action.",
                f"The robot repositions itself in preparation to grab the $colors1 cup.",
                f"The robotic arm adjusts its pose, setting up for grabbing the $colors1 cup.",
                f"The robot moves and prepares to handle the $colors1 cup."
            ])
            data.append([
                f"The gripper grasps the edge of the $colors1 cup.",
                f"The robot’s gripper clasps the edge of the $colors1 cup.",
                f"The arm grips the edge of the $colors1 cup tightly.",
                f"The robot successfully grabs the edge of the $colors1 cup.",
                f"With a steady grip, the arm secures the edge of the $colors1 cup."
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
                f"The robot positions the $colors1 cup above the $colors2 cup.",
                f"The $colors1 cup is brought into alignment with the top of the $colors2 cup.",
                f"The arm hovers the $colors1 cup directly over the $colors2 cup.",
                f"The robot prepares to stack the $colors1 cup by aligning the $colors2 cup.",
                f"The $colors1 cup is centered over the $colors2 cup."
            ])
            data.append([
                f"The robot lowers the $colors1 cup onto the $colors2 cup.",
                f"The $colors1 cup is placed gently on top of the $colors2 cup.",
                f"The robot finish the stacking the $colors1 cup by releasing the $colors2 cup.",
                f"The $colors1 cup is added to the $colors2 cup with precision.",
                f"The robot sets the $colors1 cup on top of the $colors2 cup."
            ])
        elif lang_level == 2:
            data = [[f"The robot arm grasps the $colors0 cup."],
                     [f"The robot arm grasps the $colors0 cup."],
                     [f"The arm lifts the $colors0 cup."],
                     [f"The arm stack the $colors0 cup onto the $colors2 cup."],
                     [f"The arm stack the $colors0 cup onto the $colors2 cup."],
                     [f"The robot arm grasps the $colors1 cup."],
                     [f"The robot arm grasps the $colors1 cup."],
                     [f"The arm lifts the $colors1 cup."],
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
    elif task_name == 'insert_onto_square_peg':
        if lang_level == 1:
            data.append([
                "The robotic arm starts descending toward the square ring on the table.",
                "The arm initiates its downward motion to approach the square ring.",
                "The robot carefully begins to move toward the square ring's position.",
                "Lowering steadily, the robot approaches the square ring resting on the table.",
                "The arm moves downward in preparation to pick up the square ring."
            ])
            data.append([
                "The robot lowers further to get a firm grasp on the square ring.",
                "The robotic gripper continues its descent and grasp the square ring.",
                "The arm moves down with precision to grab the square ring.",
                "The gripper approaches and grasps the square ring from the surface.",
                "The robot reaches the square ring and secures it in its grasp."
            ])
            data.append([
                "The square ring is lifted smoothly from the table surface.",
                "The robotic arm raises the square ring into the air.",
                "The robot carefully lifts the square ring off the table.",
                "With a gentle motion, the square ring is elevated above the surface.",
                "The robot pulls the square ring upward, freeing it from the table."
            ])
            data.append([
                f"The robot shifts the square ring, lining it up with the $color spoke.",
                f"The arm maneuvers the square ring into alignment above the $color spoke.",
                f"The square ring is positioned directly over the $color spoke.",
                f"The robot adjusts its grip and brings the square ring over the $color spoke.",
                f"The robot carefully aligns the square ring with the $color spoke."
            ])
            data.append([
                f"The robot slowly lowers the square ring onto the $color spoke, adjusting its angle for accuracy.",
                f"The arm tilts slightly while lowering the square ring, ensuring it slides onto the $color spoke smoothly.",
                f"Carefully, the robot guides the square ring down onto the $color spoke and releases it.",
                f"The robot places the square ring onto the $color spoke with a precise motion and then lets go.",
                f"The arm completes the task by placing and releasing the square ring on the $color spoke."
            ])
    elif task_name in {'open_drawer', 'open_drawer_long', 'open_drawer2', 'open_drawer3'}:
        if lang_level == 1:
            # lang_instruct = [f"The robot arm begins to lower itself to align the gripper with the $option handle of the drawer.",
            #                  f"The robot arm grasp the $option handle of the drawer.",
            #                  f"The robot arm pull the handle to open the drawer."]
            data.append([
                f"The robot arm lowers itself to align with the handle of the $option drawer.",
                f"The arm descends, adjusting its gripper to match the location of the handle of $option drawer.",
                f"The robotic arm moves downward, preparing to grasp the $option drawer's handle.",
                f"The arm carefully aligns its gripper with the $option drawer’s handle.",
                f"The robot begins its approach, lowering to line up with the $option drawer handle."
            ])
            data.append([
                f"The robot arm grasps the $option drawer's handle firmly.",
                f"The gripper secures the handle of the $option drawer.",
                f"The robot reaches the handle of $option drawer and closes its gripper around it.",
                f"The arm firmly takes hold of the $option drawer's handle.",
                f"The robot grips the $option drawer handle with precision."
            ])
            data.append([
                "The robot pulls the handle back, smoothly opening the $option drawer.",
                "The drawer begins to open as the robot arm applies pulling force on the $option drawer.",
                "The arm draws the handle outward, causing the $option drawer to slide open.",
                "With a steady motion, the robot opens the $option drawer by pulling on the handle.",
                "The robot arm successfully pulls the handle, revealing the $option drawer's contents."
            ])
    elif task_name == 'basketball_in_hoop':
        if lang_level == 1:
            data.append([
                f"The robot arm descends toward the ball in preparation for grasping.",
                f"The arm lowers itself, getting closer to the ball.",
                f"The robot begins to move down, directing the gripper toward the ball.",
                f"The robotic arm approaches the ball by moving downward.",
                f"Lowering its arm, the robot carefully positions itself over the ball."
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
                "The robot moves the ball toward the basketball hoop, aligns it, and lets it drop through.",
                "The arm carries the ball above the basketball hoop and releases it accurately.",
                "The robot positions the ball above the basketball hoop and drops it in.",
                "With precise movement, the robot aligns the ball over the basketball hoop and releases it.",
                "The ball is maneuvered to the basketball hoop’s position and dropped in by the gripper."
            ])
    elif task_name == 'close_box':
        if lang_level == 1:
            data.append([
                "The robot arm moves to position its gripper aligning with the box lid.",
                "The gripper is aligned precisely with the box lid.",
                "The robotic arm adjusts its position to match the orientation of the box lid.",
                "The robot aligns its gripper directly with the box lid.",
                "The arm positions the gripper so it is ready to grasp the box lid."
            ])
            data.append([
                "The gripper securely grasps the box lid.",
                "The robot closes its gripper to grab the box lid.",
                "The box lid is firmly held by the robot’s gripper.",
                "The robot grips the box lid with precision.",
                "The robotic gripper locks onto the box lid to prepare for closing."
            ])
            data.append([
                "The robot begins to rotate the box lid, partially closing the box.",
                "The arm moves in a controlled motion to rotate the box lid halfway shut.",
                "The robot performs an initial rotation of the box lid to start closing the box.",
                "The box lid is partially closed by a rotating action of the robotic arm.",
                "The robot carefully pivots the box lid to bring the box closer to a closed position."
            ])
            data.append([
                "The robot slightly adjusts the box lid further and then releases it by opening the gripper.",
                "The gripper finalizes a small motion to close the box more, then lets go of the box lid.",
                "The robot arm nudges the box lid closer to closing and opens the gripper to release it.",
                "With a gentle move, the box lid is brought closer to closing, followed by gripper release.",
                "The gripper moves the box lid a bit more before releasing it to fall naturally."
            ])
            data.append([
                "The robot arm pulls back, allowing the box lid to close under its own weight.",
                "The arm retracts, leaving the box lid to fall into place on its own.",
                "The robot finishes the task by moving away and letting the box lid close itself.",
                "After releasing, the robotic arm backs off and lets the box lid shut naturally.",
                "The robot withdraws its arm, allowing gravity to finish closing the box lid."
            ])
    elif task_name == 'empty_dishwasher':
        if lang_level == 1:
            data.append([
                "The robot arm positions its gripper in line with the dishwasher door handle.",
                "The robotic arm moves to align the gripper with the handle on the dishwasher door.",
                "The gripper is carefully aligned with the dishwasher door handle.",
                "The robot adjusts its gripper to face the dishwasher door handle directly.",
                "The arm maneuvers into place, lining up with the dishwasher door handle."
            ])
            data.append([
                "The gripper firmly grasps the dishwasher door handle.",
                "The robot closes its gripper around the handle of the dishwasher door.",
                "The handle of the dishwasher door is now securely held by the robotic gripper.",
                "The robot locks its grip onto the dishwasher door handle.",
                "The gripper engages and grabs the handle of the dishwasher door."
            ])
            data.append([
                "The robot pulls back on the handle, opening the dishwasher door.",
                "With a firm tug, the dishwasher door is opened by the robot.",
                "The robotic arm draws the handle outward to open the dishwasher door.",
                "The dishwasher door opens as the arm pulls on the handle.",
                "The robot opens the dishwasher door by pulling on the handle."
            ])
            data.append([
                "The robot arm moves around the dishwasher door, positioning the gripper above it to push.",
                "The arm bypasses the dishwasher door and raises the gripper to prepare for pushing.",
                "The gripper is moved over the dishwasher door after avoiding it, ready to apply pressure.",
                "The robot navigates around the dishwasher door and lifts the gripper above it.",
                "The arm gets into position above the dishwasher door, ready to push it down."
            ])
            data.append([
                "The robot presses the gripper against the dishwasher door to open it further.",
                "With a pushing motion, the gripper continues opening the dishwasher door.",
                "The arm pushes the dishwasher door wider using the gripper.",
                "The dishwasher door is fully opened by a downward push from the gripper.",
                "The robot completes the dishwasher door opening by pushing it with the gripper."
            ])
            data.append([
                "The gripper is aligned with the rack inside the dishwasher.",
                "The robot moves its gripper into position with the dishwasher rack.",
                "The robotic arm adjusts to match the location of the rack of the dishwasher.",
                "The gripper lines up with the front of the dishwasher rack.",
                "The robot arm targets the dishwasher rack and aligns the gripper carefully."
            ])
            data.append([
                "The robot secures the dishwasher rack by closing the gripper around it.",
                "The gripper locks onto the dishwasher rack.",
                "The dishwasher rack is firmly held by the robotic gripper.",
                "The robot clamps the gripper on the rack inside the dishwasher.",
                "With precision, the gripper grabs hold of the dishwasher rack."
            ])
            data.append([
                "The robot arm pulls the rack out of the dishwasher.",
                "The dishwasher rack is slid outward by the robot's pulling motion.",
                "The robot smoothly draws the rack out from the dishwasher.",
                "The robotic arm extends backward, pulling the dishwasher rack with it.",
                "The gripper brings the rack forward, pulling it from the dishwasher."
            ])
            data.append([
                "The gripper lets go of the dishwasher rack and slightly moves back.",
                "The robot releases the dishwasher rack and retracts the arm slightly.",
                "The dishwasher rack is released and the robot arm pulls away a bit.",
                "The robot eases off the dishwasher rack and withdraws slightly.",
                "The gripper disengages from the dishwasher rack and retracts a little."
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
                "The robotic arm raises the plate, clearing it from the dishwasher rack."
            ])
    elif task_name == 'meat_on_grill':
        if lang_level == 1:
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
            data.append([
                "The robot arm descends and lines up the gripper with the neck of the wine bottle.",
                "The robotic arm lowers and aligns its gripper precisely with the wine bottle's neck.",
                "The arm moves downward, positioning the gripper at the neck of the wine bottle.",
                "The robot gently lowers its arm, targeting the neck of the wine bottle for alignment.",
                "The gripper is aligned with the wine bottle neck as the arm moves down toward it."
            ])
            data.append([
                "The robot gripper secures the wine bottle with a firm grip.",
                "The gripper carefully grabs hold of the wine bottle.",
                "The robot closes its gripper around the wine bottle.",
                "The wine bottle is grasped tightly by the robotic gripper.",
                "The gripper locks onto the wine bottle to prepare for lifting."
            ])
            data.append([
                "The robot shifts the wine bottle to align its base with the $location rack.",
                "The gripper moves the wine bottle so the bottom lines up with the $location rack.",
                "The robot positions the wine bottle by aligning its bottom with the $location rack.",
                "The gripper adjusts the wine bottle to match the $location rack.",
                "The robotic arm aligns the bottom of the wine bottle with the specified $location rack."
            ])
            data.append([
                "The robot places the wine bottle above the $location rack and lets it go.",
                "The wine bottle is positioned above the $location rack and released onto the rack.",
                "The gripper hovers over the $location rack before releasing the wine bottle into place.",
                "The robot carefully positions the wine bottle at the $location rack and releases it.",
                "The wine bottle is lowered above the $location rack and dropped gently into the rack slot."
            ])
    elif task_name == 'put_money_in_safe':
        if lang_level == 1:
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
    elif task_name == 'put_cube_in_safe':
        if lang_level == 1:
            data.append([
                "The robot arm lowers itself and positions the gripper aside the cube.",
                "The robotic arm descends and aligns its gripper with the cube.",
                "The arm moves downward, aligning carefully with the cube on the surface.",
                "The robot brings the gripper down, centering it aside the cube.",
                "The robot arm drops down and adjusts to match the position of the cube."
            ])
            data.append([
                "The gripper closes around the cube and secures it.",
                "The robot gripper firmly grabs the cube.",
                "The robot clamps onto the cube using its gripper.",
                "The gripper catches hold of the cube with precision.",
                "The robotic gripper holds the cube tightly in place."
            ])
            data.append([
                "The gripper starts moving the cube toward the safe.",
                "The robot repositions the cube in preparation for placing it inside the safe.",
                "The gripper transports the cube toward the direction of the safe.",
                "The robot begins to shift the cube to prepare for depositing it into the safe.",
                "The cube is moved by the gripper as it prepares to store it in the safe."
            ])
            data.append([
                "The robot guides the cube to the entrance of the $location shelf.",
                "The gripper transports the cube toward the front of the $location shelf.",
                "The cube is carried to the opening of the $location shelf by the robot.",
                "The robot moves the cube right in front of the $location shelf.",
                "The gripper positions the cube at the entrance of the $location shelf."
            ])
            data.append([
                "The gripper places the cube into the $location shelf and lets go.",
                "The robot delivers the cube to the $location shelf and releases it.",
                "The gripper moves the cube inside the $location shelf and opens to drop it.",
                "The cube is set into the $location shelf and the gripper releases it.",
                "The robot positions the cube in the $location shelf and gently drops it."
            ])
    elif task_name == 'reach_and_drag':
        if lang_level == 1:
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
                "The stick is rotated by the gripper in preparation for dragging the cube.",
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
            data.append([
                "The gripper securely grips the oven switch.",
                "The robot gripper clamps onto the oven switch.",
                "The gripper closes around the oven switch.",
                "The robotic gripper grabs the oven switch on the oven.",
                "The gripper holds onto the oven switch firmly."
            ])
            data.append([
                "The robot rotates its gripper, turning the oven switch to power on the oven.",
                "The arm twists the gripper, causing the oven switch to rotate and turn on.",
                "The gripper is rotated by the robot arm, switching the oven switch to the on position.",
                "The robot performs a rotation with the gripper to activate the oven switch.",
                "The robot turns the oven on by rotating the gripper and twisting the oven switch."
            ])
    elif task_name in {'close_laptop_lid', 'close_laptop_lid2'}:
        if lang_level == 1:
            data.append([
                "The robot arm lowers and grips the laptop lid.",
                "The robotic arm descends and takes hold of the laptop lid.",
                "The robot arm moves down to grasp the laptop lid.",
                "The gripper reaches downward and clasps the laptop lid.",
                "The robot lowers its arm and securely grabs the laptop lid."
            ])
            data.append([
                "The robot arm begins to close the laptop lid, stopping just before it's fully shut.",
                "The arm slowly pushes the laptop lid down, nearly closing the laptop.",
                "The robot moves the laptop lid close to the closed position, but not all the way.",
                "The arm lowers the laptop lid to a nearly closed position.",
                "The robot carefully brings the laptop lid down, leaving it slightly open."
            ])
            data.append([
                "The robot pulls the gripper back from the laptop lid.",
                "The gripper lets go of the laptop lid and the arm retracts.",
                "The robot moves its arm away from the laptop lid.",
                "The robot disengages the gripper from the laptop lid.",
                "The robot arm retreats from the laptop lid."
            ])
    elif task_name == 'scoop_with_spatula':
        if lang_level == 1:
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
                "The robot firmly grasps the spatula handle with its gripper.",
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
                "The robot brings the cup closer to the tongue of the fridge.",
                "The robotic arm shifts the cup toward the tongue of the fridge.",
                "The arm moves the cup in the direction of the tongue of the fridge.",
                "The robot aligns the cup just in front of the tongue of the fridge.",
                "The cup is transported closer to the tongue of the fridge."
            ])
            data.append([
                "The robot presses the cup against the tongue of the fridge.",
                "The robotic arm pushes the cup into the tongue of the fridge to collect ice.",
                "The cup is moved forward to activate the tongue of the fridge.",
                "The gripper uses the cup to press the tongue of the fridge and retrieve ice.",
                "The arm pushes the cup against the tongue of the fridge to release ice into it."
            ])
    elif task_name == 'straighten_rope':
        if lang_level == 1:
            data.append([
                "The robot arm descends to grasp the rope tail.",
                "The arm lowers itself to grasp the rope tail.",
                "The robotic arm moves downward, aiming to grasp the rope tail.",
                "The robot positions the gripper to the rope tail and grasps.",
                "The arm drops toward rope tail to grasp."
            ])
            data.append([
                "The robot pulls the rope tail toward the rope tail target.",
                "The arm moves the grasped rope tail into the rope tail target.",
                "The robotic arm carries rope tail to the rope tail target.",
                "The gripper drags the rope tail to the rope tail target.",
                "The robot shifts the rope tail toward the desired rope tail target."
            ])
            data.append([
                "The arm slightly raises the gripper.",
                "The robot lifts the gripper a small distance upward.",
                "The gripper is gently elevated from its current position.",
                "The robotic arm adjusts its height by lifting slightly.",
                "The robot performs a small upward movement with the gripper."
            ])
            data.append([
                "The robot moves its gripper toward rope head.",
                "The arm shifts position to approach the rope head.",
                "The robotic arm travels closer to the rope head.",
                "The gripper glides toward the rope head.",
                "The robot navigates its gripper near the rope head."
            ])
            data.append([
                "The robot grabs the rope head.",
                "The gripper secures the rope head.",
                "The arm closes its gripper around rope head.",
                "The robot carefully grasps the rope head.",
                "The robotic arm captures the rope head."
            ])
            data.append([
                "The robot shifts the rope head toward the rope head target.",
                "The arm moves the newly grasped rope head to the rope head target.",
                "The robotic arm guides the rope head to the rope head target.",
                "The gripper drags the rope head into the rope head target.",
                "The robot carries the rope head to the rope head target."
            ])
    elif task_name == 'close_jar':
        if lang_level == 1:
            data.append([
                "The robot arm positions the gripper directly above the jar lid.",
                "The robot arm lowers the gripper over the top of the jar lid.",
                "The gripper hovers above the jar lid as the robot arm approaches.",
                "The robot arm carefully moves the gripper to align over the jar lid.",
                "The robot arm brings the gripper into position right above the jar lid."
            ])
            data.append([
                "The gripper securely grips the jar lid.",
                "The robot arm closes the gripper around the jar lid.",
                "The robot grips the jar lid firmly in preparation to move it.",
                "The robot arm engages the gripper to hold the jar lid.",
                "The robot arm clamps the gripper onto the jar lid."
            ])
            data.append([
                "The robot arm raises the jar lid into the air.",
                "The gripper lifts the jar lid away from the table.",
                "The robot arm elevates the jar lid.",
                "The jar lid is lifted upward by the robot arm.",
                "The gripper hoists the jar lid above the table."
            ])
            data.append([
                "The robot arm transports the jar lid above the $color jar.",
                "The jar lid is moved by the robot to hover over the $color jar.",
                "The robot arm shifts the jar lid to the top of the $color jar.",
                "The gripper carries the jar lid into position over the $color jar.",
                "The robot arm repositions the jar lid directly above the $color jar."
            ])
            data.append([
                "The gripper lowers the jar lid onto the $color jar.",
                "The robot arm places the jar lid gently on the $color jar.",
                "The robot aligns and sets the jar lid on top of the $color jar.",
                "The robot arm positions the jar lid atop the $color jar.",
                "The gripper puts the jar lid down onto the $color jar."
            ])
            data.append([
                "The robot arm twists the jar lid to seal the $color jar.",
                "The gripper rotates the jar lid, tightening it on the $color jar.",
                "The robot arm turns the jar lid to securely close the $color jar.",
                "The robot applies a rotational motion on the jar lid to close the $color jar.",
                "The robot arm spins the jar lid to lock it onto the $color jar."
            ])
    elif task_name == 'meat_off_grill':
        if lang_level == 1:
            data.append([
                "The robotic arm positions its gripper directly over the $meat.",
                "The robot aligns the gripper so it hovers above the $meat.",
                "The arm maneuvers the gripper to a spot just above the $meat.",
                "The gripper is moved into position over the $meat by the robot.",
                "The robotic arm adjusts the gripper's location until it is above the $meat."
            ])
            data.append([
                "The robotic gripper closes firmly around the $meat.",
                "The robot arm secures a grip on the $meat.",
                "The gripper clamps down on the $meat to hold it.",
                "The robot firmly grabs the $meat with its gripper.",
                "The arm's end-effector closes to firmly grasp the $meat."
            ])
            data.append([
                "The robotic arm raises the $meat upward off the grill.",
                "The arm elevates the $meat off the grill.",
                "The robot moves the $meat upward, lifting it off the grill.",
                "The gripper lifts the $meat off the grill.",
                "The $meat is hoisted up from the grill by the robotic arm."
            ])
            data.append([
                "The robotic arm carries the $meat to the shelf.",
                "The arm transports the $meat over to the shelf.",
                "The robot repositions the $meat onto the shelf.",
                "The gripper moves the $meat to the designated shelf.",
                "The arm shifts the $meat into position on the shelf."
            ])
            data.append([
                "The robotic arm gently places the $meat down on the shelf and lets go.",
                "The arm descends and opens the gripper to deposit the $meat on the shelf.",
                "The robot lowers the $meat onto the shelf before releasing it.",
                "The gripper sets the $meat down on the shelf and disengages.",
                "The arm carefully drops the $meat onto the shelf and opens its grip."
            ])
    elif task_name == 'place_cups_1':
        if lang_level == 1:
            data.append([
                "The robotic arm extends its gripper toward cup 1 on the table, aligning the gripper with the center of the cup 1.",
                "The robot positions its end-effector approaching the cup 1, aligning the gripper with the center of the cup 1.",
                "The arm moves the gripper in the direction of cup 1, aligning the gripper with the center of the cup 1.",
                "The system guides the gripper to the location of cup 1 on the table, aligning the gripper with the center of the cup 1.",
                "The robot navigates its gripper to align with cup 1 on the surface, aligning the gripper with the center of the cup 1."
            ])
            data.append([
                "The robotic gripper securely closes around the body of cup 1.",
                "The robot arm establishes a firm grip on the cup 1.",
                "The end-effector clamps down to hold the cup 1 firmly.",
                "The system activates the gripper to capture the cup 1.",
                "The robotic hand tightens its grasp on the cup 1 surface."
            ])
            data.append([
                "The robotic arm elevates the cup 1 vertically upward.",
                "The system raises the grasped cup 1 from the table surface.",
                "The arm executes an upward motion with the secured cup 1.",
                "The robot lifts the cup 1 clear of the table.",
                "The gripper ascends while maintaining hold of the cup 1."
            ])
            data.append([
                "The robotic arm orients the handle of cup 1 aligning with the holder slot 1.",
                "The system adjusts the orientation of cup 1 to match holder 1 alignment.",
                "The arm precisely positions the handle toward the holder 1.",
                "The robot rotates the cup to proper handle holder 1 orientation.",
                "The gripper fine-tunes the handle alignment with the holder 1."
            ])
            data.append([
                "The robotic arm guides the cup 1 handle onto the holder 1.",
                "The system executes the placement of handle on holder 1.",
                "The arm moves the aligned handle into the holder slot 1.",
                "The robot completes the handle-to-holder 1 engagement.",
                "The gripper positions the handle securely onto the holder 1."
            ])
            data.append([
                "The robotic arm successfully place the cup 1 on the holder 1.",
                "The robotic arm carefully positions the cup 1 onto the holder 1 with precision.",
                "With smooth motion, the robotic gripper places the cup 1 correctly on the holder 1.",
                "The robotic system successfully sets the cup 1 down on the holder 1 without error.",
                "The robotic arm completes the placement by gently placing the cup 1 onto the holder 1."
            ])
        elif lang_level == 2:
            data = [["The robotic arm grasps the cup 1."],
                    ["The robotic arm grasps the cup 1."],
                    ["The robotic arm lifts the cup 1."],
                    ["The robotic arm place the cup 1 onto the holder slot 1."],
                    ["The robotic arm place the cup 1 onto the holder slot 1."],
                    ["The robotic arm place the cup 1 onto the holder slot 1."]]
    elif task_name == 'place_cups_2':
        if lang_level == 1:
            data.append([
                "The robotic arm extends its gripper toward cup 1 on the table, aligning the gripper with the center of the cup 1.",
                "The robot positions its end-effector approaching the cup 1, aligning the gripper with the center of the cup 1.",
                "The arm moves the gripper in the direction of cup 1, aligning the gripper with the center of the cup 1.",
                "The system guides the gripper to the location of cup 1 on the table, aligning the gripper with the center of the cup 1.",
                "The robot navigates its gripper to align with cup 1 on the surface, aligning the gripper with the center of the cup 1."
            ])
            data.append([
                "The robotic gripper securely closes around the body of cup 1.",
                "The robot arm establishes a firm grip on the cup 1.",
                "The end-effector clamps down to hold the cup 1 firmly.",
                "The system activates the gripper to capture the cup 1.",
                "The robotic hand tightens its grasp on the cup 1 surface."
            ])
            data.append([
                "The robotic arm elevates the cup 1 vertically upward.",
                "The system raises the grasped cup 1 from the table surface.",
                "The arm executes an upward motion with the secured cup 1.",
                "The robot lifts the cup 1 clear of the table.",
                "The gripper ascends while maintaining hold of the cup 1."
            ])
            data.append([
                "The robotic arm orients the handle of cup 1 aligning with the holder slot 1.",
                "The system adjusts the orientation of cup 1 to match holder 1 alignment.",
                "The arm precisely positions the handle toward the holder 1.",
                "The robot rotates the cup to proper handle holder 1 orientation.",
                "The gripper fine-tunes the handle alignment with the holder 1."
            ])
            data.append([
                "The robotic arm guides the cup 1 handle onto the holder 1.",
                "The system executes the placement of handle on holder 1.",
                "The arm moves the aligned handle into the holder slot 1.",
                "The robot completes the handle-to-holder 1 engagement.",
                "The gripper positions the handle securely onto the holder 1."
            ])
            data.append([
                "The robotic arm successfully place the cup 1 on the holder 1.",
                "The robotic arm carefully positions the cup 1 onto the holder 1 with precision.",
                "With smooth motion, the robotic gripper places the cup 1 correctly on the holder 1.",
                "The robotic system successfully sets the cup 1 down on the holder 1 without error.",
                "The robotic arm completes the placement by gently placing the cup 1 onto the holder 1."
            ])
            data.append([
                "The robotic arm extends its gripper toward cup 2 on the table, aligning the gripper with the center of the cup 2.",
                "The robot positions its end-effector approaching the cup 2, aligning the gripper with the center of the cup 2.",
                "The arm moves the gripper in the direction of cup 2, aligning the gripper with the center of the cup 2.",
                "The system guides the gripper to the location of cup 2 on the table, aligning the gripper with the center of the cup 2.",
                "The robot navigates its gripper to align with cup 2 on the surface, aligning the gripper with the center of the cup 2."
            ])
            data.append([
                "The robotic gripper securely closes around the body of cup 2.",
                "The robot arm establishes a firm grip on the cup 2.",
                "The end-effector clamps down to hold the cup 2 firmly.",
                "The system activates the gripper to capture the cup 2.",
                "The robotic hand tightens its grasp on the cup 2 surface."
            ])
            data.append([
                "The robotic arm elevates the cup 2 vertically upward.",
                "The system raises the grasped cup 2 from the table surface.",
                "The arm executes an upward motion with the secured cup 2.",
                "The robot lifts the cup 2 clear of the table.",
                "The gripper ascends while maintaining hold of the cup 2."
            ])
            data.append([
                "The robotic arm orients the handle of cup 2 aligning with the holder slot 2.",
                "The system adjusts the orientation of cup 2 to match holder 2 alignment.",
                "The arm precisely positions the handle toward the holder 2.",
                "The robot rotates the cup to proper handle holder 2 orientation.",
                "The gripper fine-tunes the handle alignment with the holder 2."
            ])
            data.append([
                "The robotic arm guides the cup 2 handle onto the holder 2.",
                "The system executes the placement of handle on holder 2.",
                "The arm moves the aligned handle into the holder slot 2.",
                "The robot completes the handle-to-holder 2 engagement.",
                "The gripper positions the handle securely onto the holder 2."
            ])
            data.append([
                "The robotic arm successfully place the cup 2 on the holder 2.",
                "The robotic arm carefully positions the cup 2 onto the holder 2 with precision.",
                "With smooth motion, the robotic gripper places the cup 2 correctly on the holder 2.",
                "The robotic system successfully sets the cup 2 down on the holder 2 without error.",
                "The robotic arm completes the placement by gently placing the cup 2 onto the holder 2."
            ])
        elif lang_level == 2:
            data = [["The robotic arm grasps the cup 1."],
                    ["The robotic arm grasps the cup 1."],
                    ["The robotic arm lifts the cup 1."],
                    ["The robotic arm place the cup 1 onto the holder slot 1."],
                    ["The robotic arm place the cup 1 onto the holder slot 1."],
                    ["The robotic arm place the cup 1 onto the holder slot 1."],
                    ["The robotic arm grasps the cup 2."],
                    ["The robotic arm grasps the cup 2."],
                    ["The robotic arm lifts the cup 2."],
                    ["The robotic arm place the cup 2 onto the holder slot 2."],
                    ["The robotic arm place the cup 2 onto the holder slot 2."],
                    ["The robotic arm place the cup 2 onto the holder slot 2."]
                    ]
    elif task_name == 'place_cups_3':
        if lang_level == 1:
            data.append([
                "The robotic arm extends its gripper toward cup 1 on the table, aligning the gripper with the center of the cup 1.",
                "The robot positions its end-effector approaching the cup 1, aligning the gripper with the center of the cup 1.",
                "The arm moves the gripper in the direction of cup 1, aligning the gripper with the center of the cup 1.",
                "The system guides the gripper to the location of cup 1 on the table, aligning the gripper with the center of the cup 1.",
                "The robot navigates its gripper to align with cup 1 on the surface, aligning the gripper with the center of the cup 1."
            ])
            data.append([
                "The robotic gripper securely closes around the body of cup 1.",
                "The robot arm establishes a firm grip on the cup 1.",
                "The end-effector clamps down to hold the cup 1 firmly.",
                "The system activates the gripper to capture the cup 1.",
                "The robotic hand tightens its grasp on the cup 1 surface."
            ])
            data.append([
                "The robotic arm elevates the cup 1 vertically upward.",
                "The system raises the grasped cup 1 from the table surface.",
                "The arm executes an upward motion with the secured cup 1.",
                "The robot lifts the cup 1 clear of the table.",
                "The gripper ascends while maintaining hold of the cup 1."
            ])
            data.append([
                "The robotic arm orients the handle of cup 1 aligning with the cup holder 1.",
                "The system adjusts the orientation of cup 1 to match cup holder 1 alignment.",
                "The arm precisely positions the handle of cup 1 toward the cup holder 1.",
                "The robot rotates the cup 1 handle to proper cup holder 1 orientation.",
                "The gripper fine-tunes the cup 1 handle alignment with the cup holder 1."
            ])
            data.append([
                "The robotic arm guides the cup 1 handle onto the cup holder 1.",
                "The system executes the placement of cup 1 handle on cup holder 1.",
                "The arm moves the aligned cup 1 handle into the cup holder 1.",
                "The robot completes the cup handle 1 to cup holder 1 engagement.",
                "The gripper positions the cup 1 handle securely onto the cup holder 1."
            ])
            data.append([
                "The robotic arm successfully place the cup 1 on the cup holder 1.",
                "The robotic arm carefully positions the cup 1 onto the cup holder 1 with precision.",
                "With smooth motion, the robotic gripper places the cup 1 correctly on the cup holder 1.",
                "The robotic system successfully sets the cup 1 down on the cup holder 1 without error.",
                "The robotic arm completes the placement by gently placing the cup 1 onto the cup holder 1."
            ])
            data.append([
                "The robotic arm extends its gripper toward cup 2 on the table, aligning the gripper with the center of the cup 2.",
                "The robot positions its end-effector approaching the cup 2, aligning the gripper with the center of the cup 2.",
                "The arm moves the gripper in the direction of cup 2, aligning the gripper with the center of the cup 2.",
                "The system guides the gripper to the location of cup 2 on the table, aligning the gripper with the center of the cup 2.",
                "The robot navigates its gripper to align with cup 2 on the surface, aligning the gripper with the center of the cup 2."
            ])
            data.append([
                "The robotic gripper securely closes around the body of cup 2.",
                "The robot arm establishes a firm grip on the cup 2.",
                "The end-effector clamps down to hold the cup 2 firmly.",
                "The system activates the gripper to capture the cup 2.",
                "The robotic hand tightens its grasp on the cup 2 surface."
            ])
            data.append([
                "The robotic arm elevates the cup 2 vertically upward.",
                "The system raises the grasped cup 2 from the table surface.",
                "The arm executes an upward motion with the secured cup 2.",
                "The robot lifts the cup 2 clear of the table.",
                "The gripper ascends while maintaining hold of the cup 2."
            ])
            data.append([
                "The robotic arm orients the handle of cup 2 aligning with the cup holder 2.",
                "The system adjusts the orientation of cup 2 to match cup holder 2 alignment.",
                "The arm precisely positions the cup 2 handle toward the cup holder 2.",
                "The robot rotates the cup 2 handle to proper cup holder 2 orientation.",
                "The gripper fine-tunes the cup 2 handle alignment with the cup holder 2."
            ])
            data.append([
                "The robotic arm guides the cup 2 handle onto the cup holder 2.",
                "The system executes the placement of cup 2 handle on cup holder 2.",
                "The arm moves the aligned cup 2 handle into the cup holder 2.",
                "The robot completes the cup 2 handle to cup holder 2 engagement.",
                "The gripper positions the cup 2 handle securely onto the cup holder 2."
            ])
            data.append([
                "The robotic arm successfully place the cup 2 on the cup holder 2.",
                "The robotic arm carefully positions the cup 2 onto the cup holder 2 with precision.",
                "With smooth motion, the robotic gripper places the cup 2 correctly on the cup holder 2.",
                "The robotic system successfully sets the cup 2 down on the cup holder 2 without error.",
                "The robotic arm completes the placement by gently placing the cup 2 onto the cup holder 2."
            ])
            data.append([
                "The robotic arm extends its gripper toward cup 3 on the table, aligning the gripper with the center of the cup 3.",
                "The robot positions its end-effector approaching the cup 3, aligning the gripper with the center of the cup 3.",
                "The arm moves the gripper in the direction of cup 3, aligning the gripper with the center of the cup 3.",
                "The system guides the gripper to the location of cup 3 on the table, aligning the gripper with the center of the cup 3.",
                "The robot navigates its gripper to align with cup 3 on the surface, aligning the gripper with the center of the cup 3."
            ])
            data.append([
                "The robotic gripper securely closes around the body of cup 3.",
                "The robot arm establishes a firm grip on the cup 3.",
                "The end-effector clamps down to hold the cup 3 firmly.",
                "The system activates the gripper to capture the cup 3.",
                "The robotic hand tightens its grasp on the cup 3 surface."
            ])
            data.append([
                "The robotic arm elevates the cup 3 vertically upward.",
                "The system raises the grasped cup 3 from the table surface.",
                "The arm executes an upward motion with the secured cup 3.",
                "The robot lifts the cup 3 clear of the table.",
                "The gripper ascends while maintaining hold of the cup 3."
            ])
            data.append([
                "The robotic arm orients the handle of cup 3 aligning with the cup holder 3.",
                "The system adjusts the orientation of cup 3 to match cup holder 3 alignment.",
                "The arm precisely positions the cup 3 handle toward the cup holder 3.",
                "The robot rotates the cup 3 handle to proper cup holder 3 orientation.",
                "The gripper fine-tunes the cup 3 handle alignment with the cup holder 3."
            ])
            data.append([
                "The robotic arm guides the cup 3 handle onto the cup holder 3.",
                "The system executes the placement of cup 3 handle on cup holder 3.",
                "The arm moves the aligned cup 3 handle into the cup holder 3.",
                "The robot completes the cup 3 handle to cup holder 3 engagement.",
                "The gripper positions the cup 3 handle securely onto the cup holder 3."
            ])
            data.append([
                "The robotic arm successfully place the cup 3 on the cup holder 3.",
                "The robotic arm carefully positions the cup 3 onto the cup holder 3 with precision.",
                "With smooth motion, the robotic gripper places the cup 3 correctly on the cup holder 3.",
                "The robotic system successfully sets the cup 3 down on the cup holder 3 without error.",
                "The robotic arm completes the placement by gently placing the cup 3 onto the cup holder 3."
            ])
        elif lang_level == 2:
            data = [["The robotic arm grasps the cup 1."],
                    ["The robotic arm grasps the cup 1."],
                    ["The robotic arm lifts the cup 1."],
                    ["The robotic arm place the cup 1 onto the holder slot 1."],
                    ["The robotic arm place the cup 1 onto the holder slot 1."],
                    ["The robotic arm place the cup 1 onto the holder slot 1."],
                    ["The robotic arm grasps the cup 2."],
                    ["The robotic arm grasps the cup 2."],
                    ["The robotic arm lifts the cup 2."],
                    ["The robotic arm place the cup 2 onto the holder slot 2."],
                    ["The robotic arm place the cup 2 onto the holder slot 2."],
                    ["The robotic arm place the cup 2 onto the holder slot 2."],
                    ["The robotic arm grasps the cup 3."],
                    ["The robotic arm grasps the cup 3."],
                    ["The robotic arm lifts the cup 3."],
                    ["The robotic arm place the cup 3 onto the holder slot 3."],
                    ["The robotic arm place the cup 3 onto the holder slot 3."],
                    ["The robotic arm place the cup 3 onto the holder slot 3."]
                    ]
    elif task_name == 'push_buttons_1':
        if lang_level == 1:
            data.append([
                "The robotic arm positions its gripper directly over the $colors0 button and closes it.",
                "The robot moves its end effector above the $colors0 button and closes the gripper.",
                "The manipulator aligns itself with the $colors0 button and prepares by closing the gripper.",
                "The system guides the gripper to hover over the $colors0 button and initiates grasp mode.",
                "The arm precisely centers itself above the $colors0 button and secures the gripper position."
            ])
            data.append([
                "The robotic arm executes a downward motion to depress the $colors0 button.",
                "The robot applies controlled vertical force to engage the $colors0 button.",
                "The manipulator descends to make contact with and activate the $colors0 button.",
                "The arm performs the pressing action on the $colors0 button with calibrated pressure.",
                "The robot completes the button press by moving the gripper downward onto the $colors0 button."
            ])
    elif task_name == 'push_buttons_2':
        if lang_level == 1:
            data.append([
                "The robotic arm positions its gripper directly over the $colors0 button and closes it.",
                "The robot moves its end effector above the $colors0 button and closes the gripper.",
                "The manipulator aligns itself with the $colors0 button and prepares by closing the gripper.",
                "The system guides the gripper to hover over the $colors0 button and initiates grasp mode.",
                "The arm precisely centers itself above the $colors0 button and secures the gripper position."
            ])
            data.append([
                "The robotic arm executes a downward motion to depress the $colors0 button.",
                "The robot applies controlled vertical force to engage the $colors0 button.",
                "The manipulator descends to make contact with and activate the $colors0 button.",
                "The arm performs the pressing action on the $colors0 button with calibrated pressure.",
                "The robot completes the button press by moving the gripper downward onto the $colors0 button."
            ])
            data.append([
                "The robotic arm retracts and repositions its gripper above the $colors1 button's location.",
                "The robot transitions its end effector from the first button to hover over the $colors1 button.",
                "The manipulator moves in a smooth arc to position itself directly above the $colors1 button.",
                "The robotic arm brings the gripper over the $colors1 button.",
                "The arm executes a precise motion to center its gripper over the $colors1 button."
            ])
            data.append([
                "The robotic arm initiates the pressing sequence to activate the $colors1 button with controlled force.",
                "The arm moves the gripper downwards, engaging the $colors1 button.",
                "The manipulator descends vertically to make firm contact with and depress the $colors1 button.",
                "The arm applies the same calibrated pressure to the $colors1 button.",
                "The robot completes the button press by moving downward onto the $colors1 button."
            ])
    elif task_name == 'push_buttons_3':
        if lang_level == 1:
            data.append([
                "The robotic arm positions its gripper directly over the $colors0 button and closes it.",
                "The robot moves its end effector above the $colors0 button and closes the gripper.",
                "The manipulator aligns itself with the $colors0 button and prepares by closing the gripper.",
                "The system guides the gripper to hover over the $colors0 button and initiates grasp mode.",
                "The arm precisely centers itself above the $colors0 button and secures the gripper position."
            ])
            data.append([
                "The robotic arm executes a downward motion to depress the $colors0 button.",
                "The robot applies controlled vertical force to engage the $colors0 button.",
                "The manipulator descends to make contact with and activate the $colors0 button.",
                "The arm performs the pressing action on the $colors0 button with calibrated pressure.",
                "The robot completes the button press by moving the gripper downward onto the $colors0 button."
            ])
            data.append([
                "The robotic arm retracts and repositions its gripper above the $colors1 button's location.",
                "The robot transitions its end effector from the first button to hover over the $colors1 button.",
                "The manipulator moves in a smooth arc to position itself directly above the $colors1 button.",
                "The robotic arm brings the gripper over the $colors1 button.",
                "The arm executes a precise motion to center its gripper over the $colors1 button."
            ])
            data.append([
                "The robotic arm initiates the pressing sequence to activate the $colors1 button with controlled force.",
                "The arm moves the gripper downwards, engaging the $colors1 button.",
                "The manipulator descends vertically to make firm contact with and depress the $colors1 button.",
                "The arm applies the same calibrated pressure to the $colors1 button.",
                "The robot completes the button press by moving downward onto the $colors1 button."
            ])
            data.append([
                "The robotic arm moves its gripper into position above the $colors2 button.",
                "The robot navigates its end effector to the $colors2 button location.",
                "The manipulator aligns itself precisely with the $colors2 button center.",
                "The system positions the gripper at the optimal height above $colors2 button.",
                "The arm completes its movement to hover directly over the $colors2 button."
            ])
            data.append([
                "The robotic arm executes the button press on the $colors2 button.",
                "The system completes the sequence by activating the $colors2 button.",
                "The manipulator makes its final descent to engage the $colors2 button.",
                "The arm applies the last calibrated press to the $colors2 button.",
                "The robot finishes by depressing the $colors2 button with precise force."
            ])
    elif task_name == 'put_groceries_in_cupboard':
        if lang_level == 1:
            data.append([
                "The robotic arm positions its gripper directly above the $item.",
                "The robot moves its end effector to hover precisely over the $item.",
                "The manipulator aligns itself with the $item.",
                "The system guides the gripper to the optimal position above the $item.",
                "The arm places its gripper over the $item with precision."
            ])
            data.append([
                "The robotic gripper securely grasps the $item with calibrated pressure.",
                "The robot establishes a firm but gentle grip on the $item.",
                "The end effector applies the appropriate grasping force to secure the $item.",
                "The system activates the gripper to firmly hold the $item.",
                "The manipulator completes a successful grasp of the $item."
            ])
            data.append([
                "The robotic arm elevates the $item vertically with smooth motion.",
                "The robotic arm raises the $item to the target height with controlled speed.",
                "The manipulator executes a precise upward trajectory with the $item.",
                "The arm lifts the $item clear of the supporting surface.",
                "The robot performs the vertical movement to bring the $item to transport height."
            ])
            data.append([
                "The robotic arm transports the $item toward the cupboard entrance.",
                "The system moves the $item along an optimized path to the cupboard.",
                "The manipulator carries the $item to the pre-placement position of cupboard.",
                "The arm navigates the $item to the proximity of the cupboard opening.",
                "The robot translates the $item to the approach point near the cupboard."
            ])
            data.append([
                "The robotic arm carefully inserts the $item into the cupboard.",
                "The system executes the final placement motion to store the $item in the cupboard.",
                "The manipulator guides the $item to its designated storage position in the cupboard.",
                "The arm completes the storage operation by positioning the $item inside the cupboard.",
                "The robot achieves successful placement of the $item in the cupboard."
            ])
    elif task_name == 'put_item_in_drawer':
        if lang_level == 1:
            data.append([
                f"The robot arm lowers itself to align with the handle of the $option drawer.",
                f"The arm descends, adjusting its position to match the location of the handle of the $option drawer.",
                f"The robotic arm moves downward, preparing to grasp the $option drawer's handle.",
                f"The arm carefully aligns its gripper with the $option drawer’s handle.",
                f"The robot begins its approach, lowering to line up with the $option drawer handle."
            ])
            data.append([
                f"The robot arm grasps the $option drawer's handle firmly.",
                f"The gripper secures the handle of the $option drawer.",
                f"The robot reaches the handle of the $option drawer and closes its gripper around it.",
                f"The arm firmly takes hold of the $option drawer's handle.",
                f"The robot grips the $option drawer handle with precision."
            ])
            data.append([
                "The robot pulls the handle back, smoothly opening the $option drawer, and release the gripper.",
                "The $option drawer begins to open as the robot arm applies pulling force on the handle, and release the gripper.",
                "The arm draws the handle outward, causing the $option drawer to slide open, and release the gripper.",
                "With a steady motion, the robot opens the $option drawer by pulling on the handle, and release the gripper.",
                "The robot arm successfully pulls the handle, revealing the $option drawer's contents, and release the gripper."
            ])
            data.append([
                f"The robotic gripper moves to a safe position from the $option drawer.",
                f"The robot retracts its arm from the $option drawer.",
                f"The end effector withdraws from the $option drawer.",
                f"The system initiates retraction from the $option drawer.",
                f"The manipulator pulls back from the $option drawer."
            ])
            data.append([
                f"The robotic arm retracts fully and adjusts its gripper orientation.",
                f"The robot moves to a neutral position and repositions its gripper.",
                f"The manipulator withdraws to a safe distance and reconfigures for grasping.",
                f"The system executes the retraction sequence and gripper preparation.",
                f"The arm pulls back completely and prepares its gripper for the next operation."
            ])
            data.append([
                f"The robotic arm positions its gripper directly above the target item.",
                f"The robot moves its end effector to hover precisely over the item.",
                f"The manipulator aligns itself with the item's center point.",
                f"The system guides the gripper to the optimal position above the item.",
                f"The arm centers its gripper over the item with precision."
            ])
            data.append([
                f"The robotic gripper securely closes around the item with pressure.",
                f"The robot establishes a firm but gentle grip on the item.",
                f"The end effector applies the appropriate grasping force to secure the item.",
                f"The system activates the gripper to firmly hold the item.",
                f"The manipulator completes a successful grasp of the item."
            ])
            data.append([
                f"The robotic arm elevates the item vertically with smooth motion.",
                f"The system raises the item to the target height with controlled speed.",
                f"The manipulator executes a precise upward trajectory with the item.",
                f"The arm lifts the item clear of the supporting surface.",
                f"The robot performs the vertical movement to bring the item to transport height."
            ])
            data.append([
                f"The robotic arm transports the item to a position above the opened $option drawer.",
                f"The system moves the item along an optimized path to the $option drawer opening.",
                f"The manipulator carries the item to the pre-placement position over the $option drawer.",
                f"The arm navigates the item to hover directly above the $option drawer interior.",
                f"The robot translates the item to the final approach point over the $option drawer."
            ])
            data.append([
                f"The robotic arm carefully lowers the item into the opened $option drawer and releases it.",
                f"The system executes the final placement motion to deposit the item in the $option drawer.",
                f"The manipulator guides the item down into the $option drawer before opening the gripper.",
                f"The arm completes the storage operation by positioning the item inside the $option drawer.",
                f"The robot achieves successful placement by releasing the item into the $option drawer."
            ])
    elif task_name == 'put_items_in_drawer':
        if lang_level == 1:
            data.append([
                f"The robot arm lowers itself to align with the handle of the $option drawer.",
                f"The arm descends, adjusting its position to match the location of the handle of the $option drawer.",
                f"The robotic arm moves downward, preparing to grasp the $option drawer's handle.",
                f"The arm carefully aligns its gripper with the $option drawer’s handle.",
                f"The robot begins its approach, lowering to line up with the $option drawer handle."
            ])
            data.append([
                f"The robot arm grasps the $option drawer's handle firmly.",
                f"The gripper secures the $option handle of the $option drawer.",
                f"The robot reaches the $option drawer handle and closes its gripper around it.",
                f"The arm firmly takes hold of the $option drawer's handle.",
                f"The robot grips the $option drawer handle with precision."
            ])
            data.append([
                "The robot pulls the handle back, smoothly opening the $option drawer, and release the gripper.",
                "The $option drawer begins to open as the robot arm applies pulling force on the handle, and release the gripper.",
                "The arm draws the handle outward, causing the $option drawer to slide open, and release the gripper.",
                "With a steady motion, the robot opens the $option drawer by pulling on the handle, and release the gripper.",
                "The robot arm successfully pulls the handle, revealing the $option drawer's contents, and release the gripper."
            ])
            data.append([
                f"The robotic gripper moves to a safe position from the $option drawer.",
                f"The robot retracts its arm from the $option drawer.",
                f"The end effector withdraws from the $option drawer.",
                f"The system initiates retraction from the $option drawer.",
                f"The manipulator pulls back from the $option drawer."
            ])
            data.append([
                f"The robotic arm retracts fully and adjusts its gripper orientation.",
                f"The robot moves to a neutral position and repositions its gripper.",
                f"The manipulator withdraws to a safe distance and reconfigures for grasping.",
                f"The system executes the retraction sequence and gripper preparation.",
                f"The arm pulls back completely and prepares its gripper for the next operation."
            ])
            data.append([
                f"The robotic arm positions its gripper directly above the $item1.",
                f"The robot moves its end effector to hover precisely over the $item1.",
                f"The manipulator aligns itself with the $item1's center point.",
                f"The system guides the gripper to the optimal position above the $item1.",
                f"The arm centers its gripper over the $item1 with precision."
            ])
            data.append([
                f"The robotic gripper securely closes around the $item1 with pressure.",
                f"The robot establishes a firm but gentle grip on the $item1.",
                f"The end effector applies the appropriate grasping force to secure the $item1.",
                f"The system activates the gripper to firmly hold the $item1.",
                f"The manipulator completes a successful grasp of the $item1."
            ])
            data.append([
                f"The robotic arm elevates the $item1 vertically with smooth motion.",
                f"The system raises the $item1 to the target height with controlled speed.",
                f"The manipulator executes a precise upward trajectory with the $item1.",
                f"The arm lifts the $item1 clear of the supporting surface.",
                f"The robot performs the vertical movement to bring the $item1 to transport height."
            ])
            data.append([
                f"The robotic arm transports the $item1 to a position above the opened $option drawer.",
                f"The system moves the $item1 along an optimized path to the $option drawer opening.",
                f"The manipulator carries the $item1 to the pre-placement position over the $option drawer.",
                f"The arm navigates the $item1 to hover directly above the $option drawer interior.",
                f"The robot translates the $item1 to the final approach point over the $option drawer."
            ])
            data.append([
                f"The robotic arm carefully lowers the $item1 into the opened $option drawer and releases it.",
                f"The system executes the final placement motion to deposit the $item1 in the $option drawer.",
                f"The manipulator guides the $item1 down into the $option drawer before opening the gripper.",
                f"The arm completes the storage operation by positioning the $item1 inside the $option drawer.",
                f"The robot achieves successful placement by releasing the $item1 into the $option drawer."
            ])
            data.append([
                f"The robotic arm retracts fully and adjusts its gripper orientation.",
                f"The robot moves to a neutral position and repositions its gripper.",
                f"The manipulator withdraws to a safe distance and reconfigures for grasping.",
                f"The system executes the retraction sequence and gripper preparation.",
                f"The arm pulls back completely and prepares its gripper for the next operation."
            ])
            data.append([
                f"The robotic arm positions its gripper directly above the $item2.",
                f"The robot moves its end effector to hover precisely over the $item2.",
                f"The manipulator aligns itself with the $item2's center point.",
                f"The system guides the gripper to the optimal position above the $item2.",
                f"The arm centers its gripper over the $item2 with precision."
            ])
            data.append([
                f"The robotic gripper securely closes around the $item2 with pressure.",
                f"The robot establishes a firm but gentle grip on the $item2.",
                f"The end effector applies the appropriate grasping force to secure the $item2.",
                f"The system activates the gripper to firmly hold the $item2.",
                f"The manipulator completes a successful grasp of the $item2."
            ])
            data.append([
                f"The robotic arm elevates the $item2 vertically with smooth motion.",
                f"The system raises the $item2 to the target height with controlled speed.",
                f"The manipulator executes a precise upward trajectory with the $item2.",
                f"The arm lifts the $item2 clear of the supporting surface.",
                f"The robot performs the vertical movement to bring the $item2 to transport height."
            ])
            data.append([
                f"The robotic arm transports the $item2 to a position above the opened $option drawer.",
                f"The system moves the $item2 along an optimized path to the $option drawer opening.",
                f"The manipulator carries the $item2 to the pre-placement position over the $option drawer.",
                f"The arm navigates the $item2 to hover directly above the $option drawer interior.",
                f"The robot translates the $item2 to the final approach point over the $option drawer."
            ])
            data.append([
                f"The robotic arm carefully lowers the $item2 into the opened $option drawer and releases it.",
                f"The system executes the final placement motion to deposit the $item2 in the $option drawer.",
                f"The manipulator guides the $item2 down into the $option drawer before opening the gripper.",
                f"The arm completes the storage operation by positioning the $item2 inside the $option drawer.",
                f"The robot achieves successful placement by releasing the $item2 into the $option drawer."
            ])
            data.append([
                f"The robotic arm retracts fully and adjusts its gripper orientation.",
                f"The robot moves to a neutral position and repositions its gripper.",
                f"The manipulator withdraws to a safe distance and reconfigures for grasping.",
                f"The system executes the retraction sequence and gripper preparation.",
                f"The arm pulls back completely and prepares its gripper for the next operation."
            ])
            data.append([
                f"The robotic arm positions its gripper directly above the $item3.",
                f"The robot moves its end effector to hover precisely over the $item3.",
                f"The manipulator aligns itself with the $item3's center point.",
                f"The system guides the gripper to the optimal position above the $item3.",
                f"The arm centers its gripper over the $item3 with precision."
            ])
            data.append([
                f"The robotic gripper securely closes around the $item3 with pressure.",
                f"The robot establishes a firm but gentle grip on the $item3.",
                f"The end effector applies the appropriate grasping force to secure the $item3.",
                f"The system activates the gripper to firmly hold the $item3.",
                f"The manipulator completes a successful grasp of the $item3."
            ])
            data.append([
                f"The robotic arm elevates the $item3 vertically with smooth motion.",
                f"The system raises the $item3 to the target height with controlled speed.",
                f"The manipulator executes a precise upward trajectory with the $item3.",
                f"The arm lifts the $item3 clear of the supporting surface.",
                f"The robot performs the vertical movement to bring the $item3 to transport height."
            ])
            data.append([
                f"The robotic arm transports the $item3 to a position above the opened $option drawer.",
                f"The system moves the $item3 along an optimized path to the $option drawer opening.",
                f"The manipulator carries the $item3 to the pre-placement position over the $option drawer.",
                f"The arm navigates the $item3 to hover directly above the $option drawer interior.",
                f"The robot translates the $item3 to the final approach point over the $option drawer."
            ])
            data.append([
                f"The robotic arm carefully lowers the $item3 into the opened $option drawer and releases it.",
                f"The system executes the final placement motion to deposit the $item3 in the $option drawer.",
                f"The manipulator guides the $item3 down into the $option drawer before opening the gripper.",
                f"The arm completes the storage operation by positioning the $item3 inside the $option drawer.",
                f"The robot achieves successful placement by releasing the $item3 into the $option drawer."
            ])
    elif task_name == 'light_bulb_in':
        if lang_level == 1:
            data.append([
                "The robot arm moves the gripper to align with the bulb on the $color bulb holder.",
                "The robotic arm positions its gripper above the bulb on the $color bulb holder.",
                "The arm adjusts the gripper's position above the light bulb on the $color bulb holder.",
                "The robot moves its end effector toward the bulb on the $color bulb holder for alignment.",
                "The manipulator aligns the gripper with the bulb on the $color bulb holder."
            ])
            data.append([
                "The robot arm grasps the bulb on the $color bulb holder.",
                "The robotic gripper closes firmly around the bulb on the $color bulb holder.",
                "The arm secures the bulb on the $color bulb holder by clamping the gripper.",
                "The robot firmly grips the bulb on the $color bulb holder.",
                "The end effector holds onto the bulb on the $color bulb holder securely."
            ])
            data.append([
                "The robot arm lifts the light bulb.",
                "The arm raises the bulb upward.",
                "The robotic manipulator elevates the bulb.",
                "The gripper lifts the bulb from its initial position.",
                "The arm moves the bulb vertically upwards."
            ])
            data.append([
                "The robot arm aligns the light bulb with the bulb bracket.",
                "The arm positions the bulb above the bulb bracket.",
                "The robotic manipulator orients the bulb to match the bulb bracket.",
                "The gripper adjusts the bulb's angle to fit the bulb bracket.",
                "The robot aligns the bulb's base with the bulb bracket."
            ])
            data.append([
                "The robot arm lowers the light bulb on the bulb bracket.",
                "The arm gently places the bulb into the bulb bracket.",
                "The robotic manipulator descends the bulb into the bulb bracket.",
                "The gripper moves the bulb downward onto the bulb bracket.",
                "The robot inserts the bulb into the bulb bracket."
            ])
            data.append([
                "The robot arm screws the light bulb in the bulb bracket.",
                "The arm rotates the bulb to secure it in the bulb bracket.",
                "The robotic gripper twists the bulb into the bulb bracket.",
                "The manipulator turns the bulb to fasten it in the bulb bracket.",
                "The robot screws the bulb in the bulb bracket."
            ])
            data.append([
                "The robot arm retracts.",
                "The robotic arm withdraws from the bulb.",
                "The manipulator moves away from the installed bulb.",
                "The gripper releases and pulls back.",
                "The arm retreats to a neutral position."
            ])
    elif task_name == 'slide_block_to_color_target_1':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and positions the gripper on the side of the block opposite the $color target.",
                "The robot moves its gripper to the far side of the block, away from the $color target.",
                "The arm comes down and places the gripper on the reverse side of the block from the $color target.",
                "The robotic arm descends and aligns the gripper behind the block relative to the $color target.",
                "The gripper is moved downward and placed opposite the $color target side of the block."
            ])
            data.append([
                "The gripper pushes the block towards the $color target.",
                "The robot applies pressure with the gripper to slide the block toward the $color target.",
                "The block is pushed to the $color target location by the gripper.",
                "The robot gripper steadily moves the block in the direction of the $color target.",
                "The gripper pushes the block across the surface to the designated $color target."
            ])
    elif task_name == 'slide_block_to_color_target_2':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and positions the gripper on the side of the block opposite the $color target.",
                "The robot moves its gripper to the far side of the block, away from the $color target.",
                "The arm comes down and places the gripper on the reverse side of the block from the $color target.",
                "The robotic arm descends and aligns the gripper behind the block relative to the $color target.",
                "The gripper is moved downward and placed opposite the $color target side of the block."
            ])
            data.append([
                "The gripper pushes the block towards the $color target.",
                "The gripper applies force to slide the block towards the $color target.",
                "The robot pushes the block in the direction of the $color target until near contact.",
                "The block is moved forward by the gripper until approaching the $color target.",
                "The arm propels the block closer to the $color target."
            ])
            data.append([
                "The gripper moves back a little bit from the block.",
                "The gripper retracts from the block slightly to reposition.",
                "The robot arm pulls back a short distance from the block.",
                "The end effector withdraws a small amount from the block to adjust its stance.",
                "The manipulator retreats briefly from the block before the next push."
            ])
            data.append([
                "The gripper moves to another side of the block.",
                "The robotic arm shifts the gripper to the block’s another side.",
                "The manipulator repositions to another side of the block.",
                "The gripper relocates to another side of the block for the final push.",
                "The robot moves around the block to another side."
            ])
            data.append([
                "The robot arm pushes the block to the $color target.",
                "The gripper exerts force to slide the block fully onto the $color target.",
                "The robot applies a final push to position the block on the $color target.",
                "The manipulator drives the block the remaining distance to the $color target.",
                "The arm completes the task by moving the block into place on the $color target."
            ])
    elif task_name == 'place_shape_in_shape_sorter':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and positions the gripper above the $item.",
                "The robotic arm descends to hover the gripper directly over the $item.",
                "The arm moves downward, aligning the gripper precisely above the $item.",
                "The manipulator positions its end effector over the target $item.",
                "The gripper is lowered to a position hovering just above the $item."
            ])
            data.append([
                "The gripper grasps the $item.",
                "The robotic gripper closes firmly around the $item.",
                "The end effector securely clamps onto the $item.",
                "The gripper tightens its grip on the $item.",
                "The robot arm firmly grasps the $item."
            ])
            data.append([
                "The gripper lifts the $item.",
                "The arm raises the $item upward from its initial position.",
                "The gripper elevates the $item vertically.",
                "The robot lifts the $item clear of the table.",
                "The $item is hoisted into the air by the gripper."
            ])
            data.append([
                "The gripper moves $item above the corresponding $item shape on the shape sorter.",
                "The arm transports the $item to hover over its matching hole in the shape sorter.",
                "The gripper carries the $item to align with its designated shape slot on the shape sorter.",
                "The robot positions the $item directly above its corresponding cut-out on the shape sorter.",
                "The $item is moved to the area of the shape sorter where its shape matches."
            ])
            data.append([
                "The robot arm releases the $item into the shape sorter.",
                "The gripper opens to drop the $item into its proper slot on the shape sorter.",
                "The $item is released and falls into its matching shaped hole on the shape sorter.",
                "The robot lets go of the $item, allowing it to fit into the shape sorter.",
                "The manipulator deposits the $item into its corresponding opening on the shape sorter."
            ])
    elif task_name == 'stack_blocks_1':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and positions the gripper above the first $colors0 block.",
                "The robotic arm descends to hover over the first $colors0 block.",
                "The manipulator aligns its gripper with the first $colors0 block's position.",
                "The end effector moves downward to position itself over the first $colors0 block.",
                "The gripper is centered above the first $colors0 block in the stack sequence."
            ])
            data.append([
                "The gripper grasps the first $colors0 block.",
                "The robotic fingers close securely around the first $colors0 block.",
                "The end effector clamps firmly onto the first $colors0 block.",
                "The gripper acquires a solid grip on the first $colors0 block.",
                "The manipulator securely grasps the first $colors0 block."
            ])
            data.append([
                "The gripper lifts the first $colors0 block.",
                "The arm raises the first $colors0 block vertically upward.",
                "The manipulator elevates the first $colors0 block from its initial position.",
                "The gripper hoists the first $colors0 block into the air.",
                "The first $colors0 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves first $colors0 block above the target position.",
                "The arm transports the first $colors0 block to hover over the target location.",
                "The manipulator carries the first $colors0 block to the target stacking area.",
                "The gripper positions the first $colors0 block above the target it will be placed.",
                "The first $colors0 block is moved into target position for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the first $colors0 block at the target position.",
                "The gripper descends and opens to deposit the first $colors0 block at the target.",
                "The arm carefully places the first $colors0 block at the target location.",
                "The manipulator sets down the first $colors0 block in its target spot.",
                "The first $colors0 block is gently released onto the target position."
            ])
    elif task_name == 'stack_blocks_2':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and positions the gripper above the first $colors0 block.",
                "The robotic arm descends to hover over the initial first $colors0 block.",
                "The manipulator aligns its gripper with the first $colors0 block's position.",
                "The end effector moves downward to position itself over the first $colors0 block.",
                "The gripper is centered above the first $colors0 block in the stack sequence."
            ])
            data.append([
                "The gripper grasps the first $colors0 block.",
                "The robotic fingers close securely around the first $colors0 block.",
                "The end effector clamps firmly onto the first $colors0 block.",
                "The gripper acquires a solid grip on the first $colors0 block.",
                "The manipulator securely grasps the first $colors0 block."
            ])
            data.append([
                "The gripper lifts the first $colors0 block.",
                "The arm raises the first $colors0 block vertically upward.",
                "The manipulator elevates the first $colors0 block from its initial position.",
                "The gripper hoists the first $colors0 block into the air.",
                "The first $colors0 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves first $colors0 block above the target position.",
                "The arm transports the first $colors0 block to hover over the target location.",
                "The manipulator carries the first $colors0 block to the target stacking area.",
                "The gripper positions the first $colors0 block above the target it will be placed.",
                "The first $colors0 block is moved into target position for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the first $colors0 block at the target position.",
                "The gripper descends and opens to deposit the first $colors0 block at the target.",
                "The arm carefully places the first $colors0 block at the target location.",
                "The manipulator sets down the first $colors0 block in its target spot.",
                "The first $colors0 block is gently released onto the target position."
            ])
            data.append([
                "The robot arm retracts a little bit from the first $colors0 block.",
                "The gripper withdraws slightly after placement of the first $colors0 block.",
                "The arm pulls back a short distance from the first $colors0 block.",
                "The manipulator retreats to avoid collision from the first $colors0 block.",
                "The end effector moves away from the first $colors0 block to prepare for next operation."
            ])
            data.append([
                "The robot arm moves the gripper above the second $colors1 block.",
                "The manipulator positions itself over the second $colors1 block in sequence.",
                "The arm aligns the gripper with the second $colors1 block.",
                "The end effector moves to hover above the second $colors1 block.",
                "The gripper is centered on the second $colors1 block for pickup."
            ])
            data.append([
                "The gripper grasps the second $colors1 block.",
                "The robotic fingers close securely around the second $colors1 block.",
                "The end effector acquires firm hold of the second $colors1 block.",
                "The manipulator firmly grips the second $colors1 block.",
                "The gripper clamps onto the second $colors1 block with secure pressure."
            ])
            data.append([
                "The gripper lifts the second $colors1 block.",
                "The arm raises the second $colors1 block vertically upward.",
                "The manipulator elevates the second $colors1 block from its initial position.",
                "The gripper hoists the second $colors1 block into the air.",
                "The second $colors1 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves the second $colors1 block above the first $colors0 block at stacking position.",
                "The arm transports the second $colors1 block to hover over the first $colors0 block at the stacking location.",
                "The manipulator carries the second $colors1 block above the first $colors0 block at the designated stacking area.",
                "The gripper positions the second $colors1 block above the first $colors0 block at stacking position.",
                "The second $colors1 block is moved into position above the first $colors0 block for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the second $colors1 block on the first $colors0 block to stack.",
                "The gripper carefully places the second $colors1 block on top of the first $colors0 block.",
                "The arm carefully places the second $colors1 block on the first $colors0 block.",
                "The manipulator sets down the second $colors1 block on the first $colors0 block.",
                "The second $colors1 block is gently released onto the first $colors0 block."
            ])
    elif task_name == 'stack_blocks_3':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and positions the gripper above the first $colors0 block.",
                "The robotic arm descends to hover over the initial first $colors0 block.",
                "The manipulator aligns its gripper with the first $colors0 block's position.",
                "The end effector moves downward to position itself over the first $colors0 block.",
                "The gripper is centered above the first $colors0 block in the stack sequence."
            ])
            data.append([
                "The gripper grasps the first $colors0 block.",
                "The robotic fingers close securely around the first $colors0 block.",
                "The end effector clamps firmly onto the first $colors0 block.",
                "The gripper acquires a solid grip on the first $colors0 block.",
                "The manipulator securely grasps the first $colors0 block."
            ])
            data.append([
                "The gripper lifts the first $colors0 block.",
                "The arm raises the first $colors0 block vertically upward.",
                "The manipulator elevates the first $colors0 block from its initial position.",
                "The gripper hoists the first $colors0 block into the air.",
                "The first $colors0 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves first $colors0 block above the target position.",
                "The arm transports the first $colors0 block to hover over the target location.",
                "The manipulator carries the first $colors0 block to the target stacking area.",
                "The gripper positions the first $colors0 block above the target it will be placed.",
                "The first $colors0 block is moved into target position for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the first $colors0 block at the target position.",
                "The gripper descends and opens to deposit the first $colors0 block at the target.",
                "The arm carefully places the first $colors0 block at the target location.",
                "The manipulator sets down the first $colors0 block in its target spot.",
                "The first $colors0 block is gently released onto the target position."
            ])
            data.append([
                "The robot arm retracts a little bit from the first $colors0 block.",
                "The gripper withdraws slightly after placement of the first $colors0 block.",
                "The arm pulls back a short distance from the first $colors0 block.",
                "The manipulator retreats to avoid collision from the first $colors0 block.",
                "The end effector moves away from the first $colors0 block to prepare for next operation."
            ])
            data.append([
                "The robot arm moves the gripper above the second $colors1 block.",
                "The manipulator positions itself over the second $colors1 block in sequence.",
                "The arm aligns the gripper with the second $colors1 block.",
                "The end effector moves to hover above the second $colors1 block.",
                "The gripper is centered on the second $colors1 block for pickup."
            ])
            data.append([
                "The gripper grasps the second $colors1 block.",
                "The robotic fingers close securely around the second $colors1 block.",
                "The end effector acquires firm hold of the second $colors1 block.",
                "The manipulator firmly grips the second $colors1 block.",
                "The gripper clamps onto the second $colors1 block with secure pressure."
            ])
            data.append([
                "The gripper lifts the second $colors1 block.",
                "The arm raises the second $colors1 block vertically upward.",
                "The manipulator elevates the second $colors1 block from its initial position.",
                "The gripper hoists the second $colors1 block into the air.",
                "The second $colors1 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves the second $colors1 block above the first $colors0 block at stacking position.",
                "The arm transports the second $colors1 block to hover over the first $colors0 block at the stacking location.",
                "The manipulator carries the second $colors1 block above the first $colors0 block at the designated stacking area.",
                "The gripper positions the second $colors1 block above the first $colors0 block at stacking position.",
                "The second $colors1 block is moved into position above the first $colors0 block for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the second $colors1 block on the first $colors0 block to stack.",
                "The gripper carefully places the second $colors1 block on top of the first $colors0 block.",
                "The arm carefully places the second $colors1 block on the first $colors0 block.",
                "The manipulator sets down the second $colors1 block on the first $colors0 block.",
                "The second $colors1 block is gently released onto the first $colors0 block."
            ])
            data.append([
                "The robot arm retracts a little bit from the second $colors1 block.",
                "The gripper withdraws slightly after placement of the second $colors1 block.",
                "The arm pulls back a short distance from the second $colors1 block.",
                "The manipulator retreats to avoid collision from the second $colors1 block.",
                "The end effector moves away from the second $colors1 block to prepare for next operation."
            ])
            data.append([
                "The robot arm moves the gripper above the third $colors2 block.",
                "The manipulator positions itself over the third $colors2 block in sequence.",
                "The arm aligns the gripper with the third $colors2 block.",
                "The end effector moves to hover above the third $colors2 block.",
                "The gripper is centered on the third $colors2 block for pickup."
            ])
            data.append([
                "The gripper grasps the third $colors2 block.",
                "The robotic fingers close securely around the third $colors2 block.",
                "The end effector acquires firm hold of the third $colors2 block.",
                "The manipulator firmly grips the third $colors2 block.",
                "The gripper clamps onto the third $colors2 block with secure pressure."
            ])
            data.append([
                "The gripper lifts the third $colors2 block.",
                "The arm raises the third $colors2 block vertically upward.",
                "The manipulator elevates the third $colors2 block from its initial position.",
                "The gripper hoists the third $colors2 block into the air.",
                "The third $colors2 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves the third $colors2 block above the second $colors1 block at stacking position.",
                "The arm transports the third $colors2 block to hover over the second $colors1 block at the stacking location.",
                "The manipulator carries the third $colors2 block block above the second $colors1 block at the designated stacking area.",
                "The gripper positions the third $colors2 block block above the second $colors1 block at stacking position.",
                "The third $colors2 block block is moved into position above the second $colors1 block for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the third $colors2 block on the the second $colors1 block to stack.",
                "The gripper carefully places the third $colors2 block on top of the second $colors1 block.",
                "The arm carefully places the third $colors2 block on the second $colors1 block.",
                "The manipulator sets down the third $colors2 block on the second $colors1 block.",
                "The third $colors2 block is gently released onto the the second $colors1 block."
            ])
    elif task_name == 'stack_blocks_4':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and positions the gripper above the first $colors0 block.",
                "The robotic arm descends to hover over the initial first $colors0 block.",
                "The manipulator aligns its gripper with the first $colors0 block's position.",
                "The end effector moves downward to position itself over the first $colors0 block.",
                "The gripper is centered above the first $colors0 block in the stack sequence."
            ])
            data.append([
                "The gripper grasps the first $colors0 block.",
                "The robotic fingers close securely around the first $colors0 block.",
                "The end effector clamps firmly onto the first $colors0 block.",
                "The gripper acquires a solid grip on the first $colors0 block.",
                "The manipulator securely grasps the first $colors0 block."
            ])
            data.append([
                "The gripper lifts the first $colors0 block.",
                "The arm raises the first $colors0 block vertically upward.",
                "The manipulator elevates the first $colors0 block from its initial position.",
                "The gripper hoists the first $colors0 block into the air.",
                "The first $colors0 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves first $colors0 block above the target position.",
                "The arm transports the first $colors0 block to hover over the target location.",
                "The manipulator carries the first $colors0 block to the target stacking area.",
                "The gripper positions the first $colors0 block above the target it will be placed.",
                "The first $colors0 block is moved into target position for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the first $colors0 block at the target position.",
                "The gripper descends and opens to deposit the first $colors0 block at the target.",
                "The arm carefully places the first $colors0 block at the target location.",
                "The manipulator sets down the first $colors0 block in its target spot.",
                "The first $colors0 block is gently released onto the target position."
            ])
            data.append([
                "The robot arm retracts a little bit from the first $colors0 block.",
                "The gripper withdraws slightly after placement of the first $colors0 block.",
                "The arm pulls back a short distance from the first $colors0 block.",
                "The manipulator retreats to avoid collision from the first $colors0 block.",
                "The end effector moves away from the first $colors0 block to prepare for next operation."
            ])
            data.append([
                "The robot arm moves the gripper above the second $colors1 block.",
                "The manipulator positions itself over the second $colors1 block in sequence.",
                "The arm aligns the gripper with the second $colors1 block.",
                "The end effector moves to hover above the second $colors1 block.",
                "The gripper is centered on the second $colors1 block for pickup."
            ])
            data.append([
                "The gripper grasps the second $colors1 block.",
                "The robotic fingers close securely around the second $colors1 block.",
                "The end effector acquires firm hold of the second $colors1 block.",
                "The manipulator firmly grips the second $colors1 block.",
                "The gripper clamps onto the second $colors1 block with secure pressure."
            ])
            data.append([
                "The gripper lifts the second $colors1 block.",
                "The arm raises the second $colors1 block vertically upward.",
                "The manipulator elevates the second $colors1 block from its initial position.",
                "The gripper hoists the second $colors1 block into the air.",
                "The second $colors1 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves the second $colors1 block above the first $colors0 block at stacking position.",
                "The arm transports the second $colors1 block to hover over the first $colors0 block at the stacking location.",
                "The manipulator carries the second $colors1 block above the first $colors0 block at the designated stacking area.",
                "The gripper positions the second $colors1 block above the first $colors0 block at stacking position.",
                "The second $colors1 block is moved into position above the first $colors0 block for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the second $colors1 block on the first $colors0 block to stack.",
                "The gripper carefully places the second $colors1 block on top of the first $colors0 block.",
                "The arm carefully places the second $colors1 block on the first $colors0 block.",
                "The manipulator sets down the second $colors1 block on the first $colors0 block.",
                "The second $colors1 block is gently released onto the first $colors0 block."
            ])
            data.append([
                "The robot arm retracts a little bit from the second $colors1 block.",
                "The gripper withdraws slightly after placement of the second $colors1 block.",
                "The arm pulls back a short distance from the second $colors1 block.",
                "The manipulator retreats to avoid collision from the second $colors1 block.",
                "The end effector moves away from the second $colors1 block to prepare for next operation."
            ])
            data.append([
                "The robot arm moves the gripper above the third $colors2 block.",
                "The manipulator positions itself over the third $colors2 block in sequence.",
                "The arm aligns the gripper with the third $colors2 block.",
                "The end effector moves to hover above the third $colors2 block.",
                "The gripper is centered on the third $colors2 block for pickup."
            ])
            data.append([
                "The gripper grasps the third $colors2 block.",
                "The robotic fingers close securely around the third $colors2 block.",
                "The end effector acquires firm hold of the third $colors2 block.",
                "The manipulator firmly grips the third $colors2 block.",
                "The gripper clamps onto the third $colors2 block with secure pressure."
            ])
            data.append([
                "The gripper lifts the third $colors2 block.",
                "The arm raises the third $colors2 block vertically upward.",
                "The manipulator elevates the third $colors2 block from its initial position.",
                "The gripper hoists the third $colors2 block into the air.",
                "The third $colors2 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves the third $colors2 block above the second $colors1 block at stacking position.",
                "The arm transports the third $colors2 block to hover over the second $colors1 block at the stacking location.",
                "The manipulator carries the third $colors2 block block above the second $colors1 block at the designated stacking area.",
                "The gripper positions the third $colors2 block block above the second $colors1 block at stacking position.",
                "The third $colors2 block block is moved into position above the second $colors1 block for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the third $colors2 block on the the second $colors1 block to stack.",
                "The gripper carefully places the third $colors2 block on top of the second $colors1 block.",
                "The arm carefully places the third $colors2 block on the second $colors1 block.",
                "The manipulator sets down the third $colors2 block on the second $colors1 block.",
                "The third $colors2 block is gently released onto the the second $colors1 block."
            ])
            data.append([
                "The robot arm retracts a little bit from the third $colors2 block.",
                "The gripper withdraws slightly after placement of the third $colors2 block.",
                "The arm pulls back a short distance from the third $colors2 block.",
                "The manipulator retreats to avoid collision from the third $colors2 block.",
                "The end effector moves away from the third $colors2 block to prepare for next operation."
            ])
            data.append([
                "The robot arm moves the gripper above the forth $colors3 block.",
                "The manipulator positions itself over the forth $colors3 block in sequence.",
                "The arm aligns the gripper with the forth $colors3 block.",
                "The end effector moves to hover above the forth $colors3 block.",
                "The gripper is centered on the forth $colors3 block for pickup."
            ])
            data.append([
                "The gripper grasps the forth $colors3 block.",
                "The robotic fingers close securely around the forth $colors3 block.",
                "The end effector acquires firm hold of the forth $colors3 block.",
                "The manipulator firmly grips the forth $colors3 block.",
                "The gripper clamps onto the forth $colors3 block with secure pressure."
            ])
            data.append([
                "The gripper lifts the forth $colors3 block.",
                "The arm raises the forth $colors3 block vertically upward.",
                "The manipulator elevates the forth $colors3 block from its initial position.",
                "The gripper hoists the forth $colors3 block into the air.",
                "The forth $colors3 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves the forth $colors3 block above the third $colors2 block at stacking position.",
                "The arm transports the forth $colors3 block to hover over the third $colors2 block at the stacking location.",
                "The manipulator carries the forth $colors3 block block above the third $colors2 block at the designated stacking area.",
                "The gripper positions the forth $colors3 block block above the third $colors2 block at stacking position.",
                "The forth $colors3 block block is moved into position above the third $colors2 block for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the forth $colors3 block on the the third $colors2 block to stack.",
                "The gripper carefully places the forth $colors3 block on top of the third $colors2 block.",
                "The arm carefully places the forth $colors3 block on the third $colors2 block.",
                "The manipulator sets down the forth $colors3 block on the third $colors2 block.",
                "The forth $colors3 block is gently released onto the the third $colors2 block."
            ])
    elif task_name == 'sweep_to_dustpan_of_size_1':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and aligns the gripper with the stick of the broom.",
                "The robotic arm descends to position its gripper with the broom handle.",
                "The manipulator aligns its end effector with the broom's stick.",
                "The gripper moves downward to match orientation with the broom handle.",
                "The arm adjusts its position to properly align the gripper with the broomstick."
            ])
            data.append([
                "The gripper grasps the broomstick.",
                "The robotic gripper close firmly around the broom handle.",
                "The end effector clamps securely onto the broomstick.",
                "The gripper tightens its grip on the sweeping broom's shaft.",
                "The manipulator acquires a firm hold of the broom's stick."
            ])
            data.append([
                "The gripper moves the broom on the side of the dirt opposite the $size dustpan.",
                "The arm positions the broom on the far side of the dirt from the $size dustpan.",
                "The manipulator places the broom across the dirt from the $size dustpan.",
                "The gripper carries the broom to the side of the dirt furthest from the $size dustpan.",
                "The broom is moved to the opposing side of the dirt relative to the $size dustpan."
            ])
            data.append([
                "The gripper moves the broom to sweep the dust into the $size dustpan.",
                "The arm sweeps debris using the broom into the $size dustpan.",
                "The manipulator pushes dust particles with the broom toward the $size dustpan.",
                "The gripper performs a sweeping motion with the broom to collect dirt in the $size dustpan.",
                "The broom is moved across the surface to direct dust into the $size dustpan."
            ])
    elif task_name == 'sweep_to_dustpan_of_size_2':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and aligns the gripper with the stick of the broom.",
                "The robotic arm descends to position its gripper with the broom handle.",
                "The manipulator aligns its end effector with the broom's stick.",
                "The gripper moves downward to match orientation with the broom handle.",
                "The arm adjusts its position to properly align the gripper with the broomstick."
            ])
            data.append([
                "The gripper grasps the broomstick.",
                "The robotic gripper close firmly around the broom handle.",
                "The end effector clamps securely onto the broomstick.",
                "The gripper tightens its grip on the sweeping tool's shaft.",
                "The manipulator acquires a firm hold of the broom's stick."
            ])
            data.append([
                "The gripper hover the broom cross over the dirt to the side of the dirt opposite the $size dustpan.",
                "The gripper positions the broom over the dust, moving it to the side of the dirt opposite the $size dustpan.",
                "The robotic arm moves the broom over the dust to the side opposite the $size dustpan",
                "The gripper adjusts the broom’s position cross over the dirt, ensuring it is placed on the dirt’s edge away from the $size dustpan.",
                "The gripper carefully places the broom near the dirt, opposite where the $size dustpan is located."
            ])
            data.append([
                "The gripper lower the broom preparing to sweep.",
                "The gripper gently descends the broom toward the dirt, getting ready to initiate the sweeping motion.",
                "The robotic arm lowers the sweeping tool in preparation for cleaning.",
                "The gripper decreases the broom’s height, preparing to start the sweeping action.",
                "The robot carefully lowers the brush, aligning it for an efficient dirt-gathering motion."
            ])
            data.append([
                "The gripper moves the broom to sweep the dust into the $size dustpan.",
                "The arm sweeps debris using the broom into the $size dustpan.",
                "The manipulator pushes dust particles toward the $size dustpan.",
                "The gripper performs a sweeping motion to collect dirt in the $size dustpan.",
                "The broom is moved across the surface to direct dust into the $size dustpan."
            ])
    elif task_name == 'turn_tap':
        if lang_level == 1:
            data.append([
                "The robot arm grasps the $direction tap.",
                "The robotic gripper closes firmly around the $direction tap handle.",
                "The end effector securely clamps onto the $direction tap.",
                "The manipulator acquires a firm grip on the $direction tap.",
                "The robot arm firmly holds the $direction tap handle."
            ])
            data.append([
                "The gripper rotates the tap to turn $direction tap.",
                "The manipulator twists the $direction tap to control water flow.",
                "The robotic arm turns the $direction tap handle.",
                "The gripper applies rotational force to adjust the $direction tap.",
                "The end effector rotates the $direction tap to open it."
            ])
    elif task_name == 'close_fridge':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm move its gripper close to the handle of the fridge.",
                "The robot extends its gripper toward the fridge’s handle.",
                "The robot maneuvers the gripper into proximity with the fridge door handle.",
                "The robotic arm carefully approaches the refrigerator’s handle with its gripper.",
                "The robot moves its end-effector close to the fridge’s handle, ready to engage."
            ])
            data.append([
                "The robot pushes the door of the fridge using its gripper to close the fridge.",
                "The gripper applies force to the fridge door, smoothly pushing it shut.",
                "The robotic arm presses against the refrigerator door, closing it securely.",
                "Using its gripper, the robot pushes the fridge door until it fully latches.",
                "The robot close the fridge by firmly pushing the fridge door shut with its gripper."
            ])
    elif task_name == 'close_microwave':
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm move its gripper close to the handle of the microwave.",
                "The robot extends its gripper toward the microwave’s handle.",
                "The robot maneuvers the gripper into proximity with the microwave door handle.",
                "The robotic arm carefully approaches the microwave’s handle with its gripper.",
                "The robot moves its end-effector close to the microwave’s handle, ready to engage."
            ])
            data.append([
                "The push the door of the microwave using its gripper to close the microwave.",
                "The gripper applies force to the microwave door, smoothly pushing it shut.",
                "The robotic arm presses against the microwave door, closing it securely.",
                "Using its gripper, the robot pushes the microwave door until it fully latches.",
                "The robot close the microwave by firmly pushing the microwave door shut with its gripper."
            ])
    elif task_name == 'open_door':
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the door's handle.",
                "The robotic arm positions its gripper directly in front of the door handle for precise engagement.",
                "The system orients the gripper toward the handle, ensuring proper contact before grasping.",
                "The robotic arm carefully centers its gripper on the door handle in preparation for gripping.",
                "The robot moves into position, aligning its grasping mechanism with the target handle."
            ])
            data.append([
                "The robotic hand closes around the handle, ensuring a stable grip.",
                "The gripper securely clamps onto the door handle with firm pressure.",
                "The system activates its gripper, firmly seizing the door handle.",
                "The robot's end-effector tightens its hold on the handle, ready for manipulation.",
                "With precise control, the gripper latches onto the handle to initiate door opening."
            ])
            data.append([
                "The robot rotate the handle to unlock the door.",
                "The gripper twists the handle downward, releasing the door latch.",
                "The robotic arm applies torque to the handle, rotating it to the open position.",
                "The system turns the handle with controlled motion, disengaging the lock mechanism.",
                "The gripper pivots the handle, allowing the door to swing freely."
            ])
            data.append([
                "The robotic arm applies forward force, pushing the door open.",
                "The robot extends its arm, gently swinging the door outward.",
                "The system propels the door open with a controlled push motion.",
                "The gripper maintains contact while the robot moves the door ajar.",
                "The robot smoothly pushes the door until it reaches the desired opening width."
            ])
    elif task_name == 'open_box':
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the edge of the box lid.",
                "The robotic arm positions its gripper directly above the box's lid for precise engagement.",
                "The system orients the gripper toward the lid, ensuring proper contact before grasping.",
                "The robotic arm carefully centers its gripper on the box lid in preparation for lifting.",
                "The robot moves into position, aligning its grasping mechanism with the target lid."
            ])
            data.append([
                "The gripper securely clamps the box lid with firm pressure.",
                "The robotic hand closes around the lid's edge, ensuring a stable grip.",
                "The system activates its gripper, firmly seizing the box lid.",
                "The robot's end-effector tightens its hold on the lid, ready for lifting.",
                "With precise control, the gripper latches onto the lid to initiate opening."
            ])
            data.append([
                "The gripper lifts and rotates the lid upward to open the box.",
                "The robotic arm applies torque to the lid, pivoting it open about its hinge.",
                "The system raises the lid with controlled motion, revealing the box's contents.",
                "The robot executes a smooth rotational movement to swing the lid open.",
                "The gripper maintains grip while rotating the lid to its open position."
            ])
    elif task_name == 'pick_and_lift':
        if lang_level == 1:
            data = []
            data.append([
                "The robotic arm positions its gripper directly over the $color block.",
                "The robot moves its end-effector to hover above the $color block.",
                "The system aligns the gripper precisely above the center of the $color block.",
                "The robotic arm approaches from above, centering itself over the $color block.",
                "The robot adjusts its position to place the gripper directly above the target $color block."
            ])
            data.append([
                "The gripper securely closes around the $color block with firm pressure.",
                "The robotic hand clamps down on the $color block, establishing a stable grip.",
                "The system activates its gripper, firmly grasping the $color block.",
                "The robot's end-effector tightens its hold on the $color block.",
                "With precise control, the gripper latches onto the $color block for lifting."
            ])
            data.append([
                "The robotic arm vertically raises the $color block upward.",
                "The system lifts the $color block clear of the work surface.",
                "The robot elevates the $color block to mid-air position.",
                "With smooth motion, the arm raises the $color block to the desired height.",
                "The gripper maintains its hold while lifting the $color block."
            ])
            data.append([
                "The robot transports the $color block to the specified target location.",
                "The system carries the $color block through a controlled trajectory to the target.",
                "The robotic arm moves while maintaining the $color block at the correct height.",
                "With precise motion control, the robot delivers the $color block to its destination.",
                "The gripper holds the $color block steady as the arm moves it to the target position."
            ])
    elif task_name == 'pick_up_cup':
        if lang_level == 1:
            data = []
            data.append([
                f"The robot arm moves downward, aiming to grasp the $color cup.",
                f"The robotic arm descends toward the $color cup, preparing to pick it up.",
                f"Lowering smoothly, the robot targets the $color cup for pickup.",
                f"The arm begins its descent to approach the $color cup.",
                f"With precision, the robot lowers its arm toward the $color cup."
            ])
            data.append([
                f"The gripper closes around the $color cup, securing it.",
                f"The robot’s gripper clasps the $color cup with a firm hold.",
                f"The arm grips the $color cup tightly.",
                f"The robot successfully grabs the $color cup.",
                f"With a steady grip, the arm secures the $color cup."
            ])
            data.append([
                f"The robot arm raises the $color cup off the table.",
                f"The $color cup is lifted into the air.",
                f"The arm elevates the $color cup with care.",
                f"The robot smoothly lifts the $color cup.",
                f"The $color cup is brought upward by the robot arm."
            ])
    elif task_name == 'move_hanger':
        if lang_level == 1:
            data.append([
                "The robot arm moves the gripper to align with the hanger.",
                "The robotic arm positions its end effector in line with the hanger.",
                "The manipulator adjusts the gripper's position to match the hanger's orientation.",
                "The arm moves to center the gripper directly in front of the hanger.",
                "The gripper is positioned to match alignment with the target hanger."
            ])
            data.append([
                "The gripper grasps the hanger.",
                "The robotic fingers close securely around the hanger.",
                "The end effector acquires a firm grip on the hanger.",
                "The manipulator clamps onto the hanger with the gripper.",
                "The robot secures its hold on the hanger."
            ])
            data.append([
                "The robot arm lifts the hanger.",
                "The manipulator raises the hanger vertically upward.",
                "The gripper elevates the hanger from its initial position.",
                "The arm hoists the hanger clear of its current location.",
                "The hanger is lifted into the air by the robotic gripper."
            ])
            data.append([
                "The robot arm moves the hanger towards the other rack.",
                "The manipulator transports the hanger in the direction of the target rack.",
                "The gripper carries the hanger to the alternate rack location.",
                "The arm relocates the hanger toward the destination rack.",
                "The hanger is transferred through the air to the other rack."
            ])
            data.append([
                "The robot arm puts the hanger onto the other rack.",
                "The manipulator places the hanger on the destination rack.",
                "The gripper positions and releases the hanger on the target rack.",
                "The arm deposits the hanger onto the alternate clothing rack.",
                "The hanger is carefully set down on the other rack."
            ])
    elif task_name == 'hockey':
        if lang_level == 1:
            data.append([
                "The robot arm moves the gripper above the hockey stick.",
                "The robotic arm positions its end effector over the hockey stick.",
                "The manipulator aligns the gripper directly above the hockey stick.",
                "The arm moves to hover the gripper over the hockey stick.",
                "The gripper is centered above the hockey stick for acquisition."
            ])
            data.append([
                "The gripper grasps the hockey stick.",
                "The robotic fingers close securely around the hockey stick's handle.",
                "The end effector clamps firmly onto the hockey stick.",
                "The manipulator acquires a firm grip on the hockey stick.",
                "The robot secures its hold on the hockey stick."
            ])
            data.append([
                "The robot arm lifts the hockey stick.",
                "The manipulator raises the hockey stick vertically upward.",
                "The gripper elevates the hockey stick from its resting position.",
                "The arm hoists the hockey stick into striking position.",
                "The hockey stick is lifted clear of the surface by the robot."
            ])
            data.append([
                "The robot arm moves the hockey stick to the position across the hockey ball opposite the net.",
                "The manipulator positions the hockey stick behind the hockey ball, facing away from the net.",
                "The gripper places the hockey stick on the side of the hockey ball furthest from the net.",
                "The arm relocates the hockey stick to the hockey ball's opposite side relative to the net.",
                "The hockey stick is moved to a striking position behind the hockey ball, with the net in front."
            ])
            data.append([
                "The robot arm wing up the hockey stick preparing to hit.",
                "The manipulator draws the hockey stick backward for swing momentum.",
                "The gripper pulls the hockey stick to wind up for a strike.",
                "The arm retracts the hockey stick to build swinging force.",
                "The hockey stick is pulled back in preparation for the hitting motion."
            ])
            data.append([
                "The robot arm uses the hockey stick to hit the hockey ball to the net.",
                "The manipulator swings the hockey stick to propel the hockey ball toward the net.",
                "The arm executes a striking motion with the hockey stick to drive the hockey ball forward the net.",
                "The gripper maneuvers the hockey stick to shoot the hockey ball into the net.",
                "The robot performs a hitting action with the hockey stick to send the hockey ball to the net."
            ])
    elif task_name == 'wipe_desk':
        if lang_level == 1:
            data.append([
                "The robot arm moves its gripper above the sponge.",
                "Positioning itself, the gripper hovers over the sponge.",
                "The gripper aligns directly above the sponge.",
                "With precision, the gripper centers itself over the sponge.",
                "Gripper positions over sponge."
            ])
            data.append([
                "The gripper securely grasps the sponge.",
                "Activating its grip, the robot grabs the sponge.",
                "The gripper clamps down on the sponge firmly.",
                "With a quick motion, the gripper picks up the sponge.",
                "Gripper closes around sponge."
            ])
            data.append([
                "The gripper moves the sponge near the dusty area.",
                "Carrying the sponge, the gripper approaches the dust.",
                "The sponge is brought close to the initial dust-covered spot.",
                "The robot positions the sponge near the debris.",
                "Gripper relocates sponge toward dust."
            ])
            data.append([
                "The robot begins wiping by moving the sponge across the dust.",
                "With a sweeping motion, the sponge collects dust.",
                "The sponge glides over the surface, removing dust.",
                "The robot cleans by dragging the sponge along the desk.",
                "First wipe: sponge moves to gather dust."
            ])
            data.append([
                "The robot continues wiping, making another pass with the sponge.",
                "A second sweep with the sponge ensures more dust is collected.",
                "The sponge moves again, clearing residual particles.",
                "Repeating the motion, the robot scrubs the desk with the sponge once more.",
                "Second wipe: sponge retraces path for thorough cleaning."
            ])
            data.append([
                "The robot performs an additional wiping motion with the sponge for coverage.",
                "The sponge sweeps back, ensuring no dust is left behind.",
                "Another pass of the sponge is made to maximize cleanliness.",
                "The robot systematically covers more of the desk surface with the sponge.",
                "Third wipe with the sponge: overlapping strokes improve cleaning."
            ])
            data.append([
                "The sponge moves in a different direction to capture dust.",
                "Changing angles, the robot ensures full desk coverage with the sponge.",
                "A crosswise wipe using the sponge helps dislodge remaining debris.",
                "The robot adjusts sponge's wiping pattern for efficiency.",
                "Fourth wipe with the sponge: multidirectional cleaning."
            ])
            data.append([
                "The robot makes a final detailed wipe with the sponge for remaining dust.",
                "Focusing on problem areas, the sponge applies extra pressure.",
                "A slower, deliberate wipe with the sponge ensures complete dust removal.",
                "The sponge polishes the surface in its last motion.",
                "Fifth wipe with the sponge: precision cleaning pass."
            ])
            data.append([
                "One last wipe with the sponge guarantees a spotless desk.",
                "The robot performs a finishing sweep with the sponge for perfection.",
                "The sponge glides smoothly for a final clean.",
                "A concluding wipe with the sponge ensures no particles remain.",
                "Sixth wipe with the sponge: final dust collection."
            ])
            data.append([
                "The robot moves the sponge aside.",
                "With the task complete, the gripper retracts the sponge.",
                "The sponge is moved aside, leaving a clean surface.",
                "The gripper relocates the sponge to its resting position.",
                "Gripper removes sponge from workspace."
            ])
    elif task_name in {'close_fridge', 'close_fridge2'}:
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm move its gripper close to the handle of the fridge door.",
                "The robot extends its gripper toward the fridge door’s handle.",
                "The robot maneuvers the gripper into proximity with the fridge door handle.",
                "The robotic arm carefully approaches the fridge door’s handle with its gripper.",
                "The robot moves its end-effector close to the fridge door’s handle, ready to engage."
            ])
            data.append([
                "The robot pushes the fridge door using its gripper to close the fridge.",
                "The gripper applies force to the fridge door, smoothly pushing it shut.",
                "The robotic arm presses against the fridge door, closing it securely.",
                "Using its gripper, the robot pushes the fridge door until it fully latches.",
                "The robot close the fridge by firmly pushing the fridge door shut with its gripper."
            ])
    elif task_name in {'close_microwave', 'close_microwave2'}:
        if lang_level == 1:
            data = []
            data.append([
                "The robot arm move its gripper close to the handle of the microwave door.",
                "The robot extends its gripper toward the microwave door’s handle.",
                "The robot maneuvers the gripper into proximity with the microwave door handle.",
                "The robotic arm carefully approaches the microwave door’s handle with its gripper.",
                "The robot moves its end-effector close to the microwave door’s handle, ready to engage."
            ])
            data.append([
                "The push the microwave door using its gripper to close the microwave.",
                "The gripper applies force to the microwave door, smoothly pushing it shut.",
                "The robotic arm presses against the microwave door, closing it securely.",
                "Using its gripper, the robot pushes the microwave door until it fully latches.",
                "The robot close the microwave by firmly pushing the microwave door shut with its gripper."
            ])
    elif task_name in {'open_door', 'open_door2'}:
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the door handle.",
                "The robotic arm positions its gripper directly in front of the door handle for precise engagement.",
                "The system orients the gripper toward the door handle, ensuring proper contact before grasping.",
                "The robotic arm carefully centers its gripper on the door handle in preparation for gripping.",
                "The robot moves into position, aligning its grasping mechanism with the door handle."
            ])
            data.append([
                "The robotic hand closes around the door handle, ensuring a stable grip.",
                "The gripper securely clamps onto the door handle with firm pressure.",
                "The system activates its gripper, firmly seizing the door handle.",
                "The robot's end-effector tightens its hold on the door handle, ready for manipulation.",
                "With precise control, the gripper latches onto the door handle to initiate door opening."
            ])
            data.append([
                "The robot rotate the door handle to unlock the door.",
                "The gripper twists the door handle downward, releasing the door latch.",
                "The robotic arm applies torque to the door handle, rotating it to the open position.",
                "The system turns the door handle with controlled motion, disengaging the lock mechanism.",
                "The gripper pivots the door handle, allowing the door to swing freely."
            ])
            data.append([
                "The robotic arm applies forward force on the door handle, pushing the door open.",
                "The robot extends its arm to push the door handle, gently swinging the door outward.",
                "The system propels the door open with a controlled push motion on the door handle.",
                "The gripper maintains contact with the door handle while the robot moves the door open.",
                "The robot smoothly pushes the door handle until it reaches the desired opening width."
            ])
    elif task_name in {'open_box', 'open_box2'}:
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the edge of the box lid.",
                "The robotic arm positions its gripper directly above the box lid for precise engagement.",
                "The system orients the gripper toward the box lid, ensuring proper contact before grasping.",
                "The robotic arm carefully aligns its gripper with the box lid in preparation for lifting.",
                "The robot moves into position, aligning its grasping mechanism with the box lid."
            ])
            data.append([
                "The gripper securely clamps the box lid with firm pressure.",
                "The robotic hand closes around the box lid's edge, ensuring a stable grip.",
                "The system activates its gripper, firmly seizing the box lid.",
                "The robot's end-effector tightens its hold on the box lid, ready for lifting.",
                "With precise control, the gripper latches onto the box lid to initiate opening."
            ])
            data.append([
                "The gripper lifts and rotates the box lid upward to open the box.",
                "The robotic arm applies torque to the box lid, pivoting it open about its hinge.",
                "The system raises the box lid with controlled motion, revealing the box's contents.",
                "The robot executes a smooth rotational movement to swing the box lid open.",
                "The gripper maintains grip while rotating the box lid to its open position."
            ])
    elif task_name == 'pick_and_lift':
        if lang_level == 1:
            data = []
            data.append([
                "The robotic arm positions its gripper directly over the $color block.",
                "The robot moves its end-effector to hover above the $color block.",
                "The system aligns the gripper precisely above the center of the $color block.",
                "The robotic arm approaches from above, centering itself over the $color block.",
                "The robot adjusts its position to place the gripper directly above the target $color block."
            ])
            data.append([
                "The gripper securely closes around the $color block with firm pressure.",
                "The robotic hand clamps down on the $color block, establishing a stable grip.",
                "The system activates its gripper, firmly grasping the $color block.",
                "The robot's end-effector tightens its hold on the $color block.",
                "With precise control, the gripper latches onto the $color block for lifting."
            ])
            data.append([
                "The robotic arm vertically raises the $color block upward.",
                "The system lifts the $color block clear of the work surface.",
                "The robot elevates the $color block to mid-air position.",
                "With smooth motion, the arm raises the $color block to the desired height.",
                "The gripper maintains its hold while lifting the $color block."
            ])
            data.append([
                "The robot transports the $color block to the specified target location.",
                "The system carries the $color block through a controlled trajectory to the target.",
                "The robotic arm moves while maintaining the $color block at the correct height.",
                "With precise motion control, the robot delivers the $color block to its destination.",
                "The gripper holds the $color block steady as the arm moves it to the target position."
            ])
    elif task_name == 'pick_up_cup':
        if lang_level == 1:
            data = []
            data.append([
                f"The robot arm moves downward, aiming to grasp the $color cup.",
                f"The robotic arm descends toward the $color cup, preparing to pick it up.",
                f"Lowering smoothly, the robot targets the $color cup for pickup.",
                f"The arm begins its descent to approach the $color cup.",
                f"With precision, the robot lowers its arm toward the $color cup."
            ])
            data.append([
                f"The gripper closes around the $color cup, securing it.",
                f"The robot’s gripper clasps the $color cup with a firm hold.",
                f"The arm grips the $color cup tightly.",
                f"The robot successfully grabs the $color cup.",
                f"With a steady grip, the arm secures the $color cup."
            ])
            data.append([
                f"The robot arm raises the $color cup off the table.",
                f"The $color cup is lifted into the air.",
                f"The arm elevates the $color cup with care.",
                f"The robot smoothly lifts the $color cup.",
                f"The $color cup is brought upward by the robot arm."
            ])
    elif task_name == 'lamp_on':
        if lang_level == 1:
            data.append([
                "The robotic arm positions its gripper directly over the button and closes it.",
                "The robot moves its end effector above the button and closes the gripper.",
                "The manipulator aligns itself with the button and prepares by closing the gripper.",
                "The system guides the gripper to hover over the button and initiates grasp mode.",
                "The arm precisely centers itself above the button and secures the gripper position."
            ])
            data.append([
                "The robotic arm executes a downward motion to depress the button to turn the lamp on.",
                "The robot applies controlled vertical force to engage the button to turn the lamp on.",
                "The manipulator descends to make contact with and activate the button to turn the lamp on.",
                "The arm performs the pressing action on the button with calibrated pressure to turn the lamp on.",
                "The robot completes the button press by moving the gripper downward onto the button to turn the lamp on."
            ])
    elif task_name == 'pick_and_lift_cylinder':
        if lang_level == 1:
            data = []
            data.append([
                "The robotic arm positions its gripper directly over the $color cylinder.",
                "The robot moves its end-effector to hover above the $color cylinder.",
                "The system aligns the gripper precisely above the center of the $color cylinder.",
                "The robotic arm approaches from above, centering itself over the $color cylinder.",
                "The robot adjusts its position to place the gripper directly above the $color cylinder."
            ])
            data.append([
                "The gripper securely closes around the $color cylinder with firm pressure.",
                "The robotic hand clamps down on the $color cylinder, establishing a stable grip.",
                "The system activates its gripper, firmly grasping the $color cylinder.",
                "The robot's end-effector tightens its hold on the $color cylinder.",
                "With precise control, the gripper latches onto the $color cylinder for lifting."
            ])
            data.append([
                "The robotic arm vertically raises the $color cylinder upward.",
                "The system lifts the $color cylinder clear of the work surface.",
                "The robot elevates the $color cylinder to mid-air position.",
                "With smooth motion, the arm raises the $color cylinder to the desired height.",
                "The gripper maintains its hold while lifting the $color cylinder."
            ])
            data.append([
                "The robot transports the $color cylinder to the specified target location.",
                "The system carries the $color cylinder through a controlled trajectory to the target.",
                "The robotic arm moves the $color cylinder to the target position.",
                "With precise motion control, the robot delivers the $color cylinder to its target.",
                "The gripper holds the $color cylinder steady as the arm moves it to the target position."
            ])
    elif task_name == 'pick_and_lift_star':
        if lang_level == 1:
            data = []
            data.append([
                "The robotic arm positions its gripper directly over the $color star.",
                "The robot moves its end-effector to hover above the $color star.",
                "The system aligns the gripper precisely above the center of the $color star.",
                "The robotic arm approaches from above, centering itself over the $color star.",
                "The robot adjusts its position to place the gripper directly above the $color star."
            ])
            data.append([
                "The gripper securely closes around the $color star with firm pressure.",
                "The robotic hand clamps down on the $color star, establishing a stable grip.",
                "The system activates its gripper, firmly grasping the $color star.",
                "The robot's end-effector tightens its hold on the $color star.",
                "With precise control, the gripper latches onto the $color star for lifting."
            ])
            data.append([
                "The robotic arm vertically raises the $color star upward.",
                "The system lifts the $color star clear of the work surface.",
                "The robot elevates the $color star to mid-air position.",
                "With smooth motion, the arm raises the $color star to the desired height.",
                "The gripper maintains its hold while lifting the $color star."
            ])
            data.append([
                "The robot transports the $color star to the specified target location.",
                "The system carries the $color star through a controlled trajectory to the target.",
                "The robotic arm moves the $color star to the target position.",
                "With precise motion control, the robot delivers the $color star to its target.",
                "The gripper holds the $color star steady as the arm moves it to the target position."
            ])
    elif task_name == 'pick_and_lift_moon':
        if lang_level == 1:
            data = []
            data.append([
                "The robotic arm positions its gripper directly over the $color moon.",
                "The robot moves its end-effector to hover above the $color moon.",
                "The system aligns the gripper precisely above the center of the $color moon.",
                "The robotic arm approaches from above, centering itself over the $color moon.",
                "The robot adjusts its position to place the gripper directly above the $color moon."
            ])
            data.append([
                "The gripper securely closes around the $color moon with firm pressure.",
                "The robotic hand clamps down on the $color moon, establishing a stable grip.",
                "The system activates its gripper, firmly grasping the $color moon.",
                "The robot's end-effector tightens its hold on the $color moon.",
                "With precise control, the gripper latches onto the $color moon for lifting."
            ])
            data.append([
                "The robotic arm vertically raises the $color moon upward.",
                "The system lifts the $color moon clear of the work surface.",
                "The robot elevates the $color moon to mid-air position.",
                "With smooth motion, the arm raises the $color moon to the desired height.",
                "The gripper maintains its hold while lifting the $color moon."
            ])
            data.append([
                "The robot transports the $color moon to the specified target location.",
                "The system carries the $color moon through a controlled trajectory to the target.",
                "The robotic arm moves the $color moon to the target position.",
                "With precise motion control, the robot delivers the $color moon to its target.",
                "The gripper holds the $color moon steady as the arm moves it to the target position."
            ])
    elif task_name == 'pick_and_lift_toy':
        if lang_level == 1:
            data = []
            data.append([
                "The robotic arm positions its gripper directly over the $color toy.",
                "The robot moves its end-effector to hover above the $color toy.",
                "The system aligns the gripper precisely above the center of the $color toy.",
                "The robotic arm approaches from above, centering itself over the $color toy.",
                "The robot adjusts its position to place the gripper directly above the $color toy."
            ])
            data.append([
                "The gripper securely closes around the $color toy with firm pressure.",
                "The robotic hand clamps down on the $color toy, establishing a stable grip.",
                "The system activates its gripper, firmly grasping the $color toy.",
                "The robot's end-effector tightens its hold on the $color toy.",
                "With precise control, the gripper latches onto the $color toy for lifting."
            ])
            data.append([
                "The robotic arm vertically raises the $color toy upward.",
                "The system lifts the $color toy clear of the work surface.",
                "The robot elevates the $color toy to mid-air position.",
                "With smooth motion, the arm raises the $color toy to the desired height.",
                "The gripper maintains its hold while lifting the $color toy."
            ])
            data.append([
                "The robot transports the $color toy to the specified target location.",
                "The system carries the $color toy through a controlled trajectory to the target.",
                "The robotic arm moves the $color toy to the target position.",
                "With precise motion control, the robot delivers the $color toy to its target.",
                "The gripper holds the $color toy steady as the arm moves it to the target position."
            ])
    elif task_name in {'close_door'}:
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the door handle.",
                "The robotic arm positions its gripper directly in front of the door handle for precise engagement.",
                "The system orients the gripper toward the door handle, ensuring proper contact before grasping.",
                "The robotic arm carefully centers its gripper on the door handle in preparation for gripping.",
                "The robot moves into position, aligning its grasping mechanism with the door handle."
            ])
            data.append([
                "The robotic hand closes around the door handle and rotate the handle to unlock the door.",
                "The gripper securely clamps onto the door handle with firm pressure and twists the handle downward.",
                "The system firmly seizes the door handle and applies torque to the handle, rotating it to the open position.",
                "The robot's end-effector tightens its hold on the door handle, and turns the handle with controlled motion.",
                "With precise control, the gripper latches onto the door handle and pivots the handle."
            ])
            data.append([
                "The robotic arm applies backward force, pulling the door close.",
                "The robot arm retracts, applying force to pull the door close.",
                "The robotic arm exerts a rearward force, drawing the door close.",
                "The gripper maintains contact while the robot moves the door close.",
                "The robot smoothly pulls the door until it is closed."
            ])
    elif task_name == 'toilet_seat_up':
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the edge of the toilet seat.",
                "The robotic arm positions its gripper directly above the toilet seat for precise engagement.",
                "The system orients the gripper toward the toilet seat, ensuring proper contact before grasping.",
                "The robotic arm carefully aligns its gripper with the toilet seat in preparation for lifting.",
                "The robot moves into position, aligning its grasping mechanism with the target toilet seat."
            ])
            data.append([
                "The gripper securely clamps the toilet seat with firm pressure.",
                "The robotic hand closes around the toilet seat's edge, ensuring a stable grip.",
                "The system activates its gripper, firmly seizing the toilet seat.",
                "The robot's end-effector tightens its hold on the toilet seat, ready for lifting.",
                "With precise control, the gripper latches onto the toilet seat to initiate opening."
            ])
            data.append([
                "The gripper lifts and rotates the toilet seat upward to open the toilet.",
                "The robotic arm applies torque to the toilet seat, pivoting it open about its hinge.",
                "The system raises the toilet seat with controlled motion.",
                "The robot executes a smooth rotational movement to swing the toilet seat open.",
                "The gripper maintains grip while rotating the toilet seat to its open position."
            ])
    elif task_name == 'open_fridge':
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the fridge door's handle.",
                "The robotic arm positions its gripper directly in front of the fridge door handle for precise engagement.",
                "The system orients the gripper toward the fridge door handle, ensuring proper contact before grasping.",
                "The robotic arm carefully centers its gripper on the fridge handle in preparation for gripping.",
                "The robot moves into position, aligning its grasping mechanism with the target handle."
            ])
            data.append([
                "The robotic hand closes around the fridge door handle, ensuring a stable grip.",
                "The gripper securely clamps onto the fridge door handle with firm pressure.",
                "The system activates its gripper, firmly seizing the fridge door handle.",
                "The robot's end-effector tightens its hold on the fridge door handle, ready for manipulation.",
                "With precise control, the gripper latches onto the fridge door handle to initiate fridge opening."
            ])
            data.append([
                "The robotic arm applies backward force, pulling the fridge door open.",
                "The robot arm retracts, applying force to pull the fridge door open.",
                "The robotic arm exerts a rearward force, drawing the fridge door open.",
                "The gripper maintains contact while the robot moves the fridge door open.",
                "The robot smoothly pulls the fridge door until it is open."
            ])
    elif task_name == 'open_laptop_lid':
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the edge of the laptop lid.",
                "The robotic arm positions its gripper directly above the laptop lid for precise engagement.",
                "The system orients the gripper toward the laptop lid, ensuring proper contact before grasping.",
                "The robotic arm carefully aligns its gripper with the laptop lid in preparation for lifting.",
                "The robot moves into position, aligning its grasping mechanism with the laptop lid."
            ])
            data.append([
                "The gripper securely clamps the laptop lid with firm pressure.",
                "The robotic hand closes around the laptop lid's edge, ensuring a stable grip.",
                "The system activates its gripper, firmly seizing the laptop lid.",
                "The robot's end-effector tightens its hold on the laptop lid, ready for lifting.",
                "With precise control, the gripper latches onto the laptop lid to initiate opening."
            ])
            data.append([
                "The gripper lifts and rotates the laptop lid upward to open the laptop.",
                "The robotic arm applies torque to the laptop lid, pivoting it open about its hinge.",
                "The system raises the laptop lid with controlled motion, revealing the laptop's contents.",
                "The robot executes a smooth rotational movement to swing the laptop lid open.",
                "The gripper maintains grip while rotating the laptop lid to its open position."
            ])
            data.append([
                "The robot pulls the gripper back from the laptop lid.",
                "The gripper lets go of the laptop lid and the arm retracts.",
                "The robot moves its arm away from the laptop lid.",
                "The robot disengages the gripper from the laptop lid.",
                "The robot arm retreats from the laptop lid."
            ])
    elif task_name == 'open_microwave':
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the microwave door's handle.",
                "The robotic arm positions its gripper directly in front of the microwave door handle for precise engagement.",
                "The system orients the gripper toward the microwave door handle, ensuring proper contact before grasping.",
                "The robotic arm carefully centers its gripper on the microwave door handle in preparation for gripping.",
                "The robot moves into position, aligning its grasping mechanism with the microwave door handle."
            ])
            data.append([
                "The robotic hand closes around the microwave door handle, ensuring a stable grip.",
                "The gripper securely clamps onto the microwave door handle with firm pressure.",
                "The system activates its gripper, firmly seizing the microwave door handle.",
                "The robot's end-effector tightens its hold on the microwave door handle, ready for manipulation.",
                "With precise control, the gripper latches onto the microwave door handle to initiate microwave opening."
            ])
            data.append([
                "The robotic arm applies backward force, pulling the microwave door open.",
                "The robot arm retracts, applying force to pull the microwave door open.",
                "The robotic arm exerts a rearward force, drawing the microwave door open.",
                "The gripper maintains contact while the robot moves the microwave door open.",
                "The robot smoothly pulls the microwave door until it is open."
            ])
    elif task_name == 'close_drawer':
        if lang_level == 1:
            data.append([
                f"The robot arm lowers itself to align with the handle of the $option drawer.",
                f"The arm descends, adjusting its position to match the location of the handle of the $option drawer.",
                f"The robotic arm moves downward, preparing to grasp the $option drawer's handle.",
                f"The arm carefully aligns its gripper with the $option drawer’s handle.",
                f"The robot begins its approach, lowering to line up with the $option drawer handle."
            ])
            data.append([
                "The robot pushes the handle, smoothly closing the $option drawer.",
                "The $option drawer begins to close as the robot arm applies pushing force on the handle.",
                "The arm pushes the handle inward, causing the $option drawer to slide close.",
                "With a steady motion, the robot closes the $option drawer by pushing on the handle.",
                "The robot arm successfully pushes the handle to close the $option drawer."
            ])
    elif task_name in {'close_grill'}:
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the grill handle.",
                "The robotic arm positions its gripper directly in front of the grill handle for precise engagement.",
                "The system orients the gripper toward the grill handle, ensuring proper contact before grasping.",
                "The robotic arm carefully centers its gripper on the grill handle in preparation for gripping.",
                "The robot moves into position, aligning its grasping mechanism with the grill handle."
            ])
            data.append([
                "The robotic hand closes around the grill's handle.",
                "The gripper securely clamps onto the grill handle with firm pressure.",
                "The system firmly seizes the grill handle.",
                "The robot's end-effector tightens its hold on the grill handle.",
                "With precise control, the gripper latches onto the grill handle."
            ])
            data.append([
                "The robot begins to rotate the grill handle, closing the grill.",
                "The arm moves in a controlled motion on the grill handle to rotate the grill shut.",
                "The robot performs an initial rotation of the grill handle to start closing the grill.",
                "The grill is closed by a rotating action of the robotic arm on the grill handle.",
                "The robot carefully pivots the grill handle to bring the grill closer to a closed position."
            ])
    elif task_name == 'push_buttons_4':
        if lang_level == 1:
            data.append([
                "The robotic arm positions its gripper directly over the $colors0 button and closes it.",
                "The robot moves its end effector above the $colors0 button and closes the gripper.",
                "The manipulator aligns itself with the $colors0 button and prepares by closing the gripper.",
                "The system guides the gripper to hover over the $colors0 button and initiates grasp mode.",
                "The arm precisely centers itself above the $colors0 button and secures the gripper position."
            ])
            data.append([
                "The robotic arm executes a downward motion to depress the $colors0 button.",
                "The robot applies controlled vertical force to engage the $colors0 button.",
                "The manipulator descends to make contact with and activate the $colors0 button.",
                "The arm performs the pressing action on the $colors0 button with calibrated pressure.",
                "The robot completes the button press by moving the gripper downward onto the $colors0 button."
            ])
            data.append([
                "The robotic arm retracts and repositions its gripper above the $colors1 button's location.",
                "The robot transitions its end effector from the first button to hover over the $colors1 button.",
                "The manipulator moves in a smooth arc to position itself directly above the $colors1 button.",
                "The robotic arm brings the gripper over the $colors1 button.",
                "The arm executes a precise motion to center its gripper over the $colors1 button."
            ])
            data.append([
                "The robotic arm initiates the pressing sequence to activate the $colors1 button with controlled force.",
                "The arm moves the gripper downwards, engaging the $colors1 button.",
                "The manipulator descends vertically to make firm contact with and depress the $colors1 button.",
                "The arm applies the same calibrated pressure to the $colors1 button.",
                "The robot completes the button press by moving downward onto the $colors1 button."
            ])
            data.append([
                "The robotic arm moves its gripper into position above the $colors2 button.",
                "The robot navigates its end effector to the $colors2 button location.",
                "The manipulator aligns itself precisely with the $colors2 button center.",
                "The system positions the gripper at the optimal height above $colors2 button.",
                "The arm completes its movement to hover directly over the $colors2 button."
            ])
            data.append([
                "The robotic arm executes the button press on the $colors2 button.",
                "The system completes the sequence by activating the $colors2 button.",
                "The manipulator makes its final descent to engage the $colors2 button.",
                "The arm applies the last calibrated press to the $colors2 button.",
                "The robot finishes by depressing the $colors2 button with precise force."
            ])
            data.append([
                "The robotic arm moves its gripper into position above the $colors3 button.",
                "The robot navigates its end effector to the $colors3 button location.",
                "The manipulator aligns itself precisely with the $colors3 button center.",
                "The system positions the gripper at the optimal height above $colors3 button.",
                "The arm completes its movement to hover directly over the $colors3 button."
            ])
            data.append([
                "The robotic arm executes the button press on the $colors3 button.",
                "The system completes the sequence by activating the $colors3 button.",
                "The manipulator makes its final descent to engage the $colors3 button.",
                "The arm applies the last calibrated press to the $colors3 button.",
                "The robot finishes by depressing the $colors3 button with precise force."
            ])
    elif task_name == 'take_shoes_out_of_box':
        if lang_level == 1:
            data = []
            data.append([
                "The robot adjusts its end-effector to align perfectly with the edge of the box lid.",
                "The robotic arm positions its gripper directly above the box lid for precise engagement.",
                "The system orients the gripper toward the box lid, ensuring proper contact before grasping.",
                "The robotic arm carefully aligns its gripper with the box lid in preparation for lifting.",
                "The robot moves into position, aligning its grasping mechanism with the box lid."
            ])
            data.append([
                "The gripper securely clamps the box lid with firm pressure.",
                "The robotic hand closes around the box lid's edge, ensuring a stable grip.",
                "The system activates its gripper, firmly seizing the box lid.",
                "The robot's end-effector tightens its hold on the box lid, ready for lifting.",
                "With precise control, the gripper latches onto the box lid to initiate opening."
            ])
            data.append([
                "The gripper lifts and rotates the box lid upward to open the box.",
                "The robotic arm applies torque to the box lid, pivoting it open about its hinge.",
                "The system raises the box lid with controlled motion, revealing the box's contents.",
                "The robot executes a smooth rotational movement to swing the box lid open.",
                "The gripper maintains grip while rotating the box lid to its open position."
            ])
            data.append([
                "The robot pulls the gripper back from the box lid.",
                "The gripper lets go of the box lid and the arm retracts.",
                "The robot moves its arm away from the box lid.",
                "The robot disengages the gripper from the box lid.",
                "The robot arm retreats from the box lid."
            ])
            data.append([
                f"The robot arm moves downward, aiming to grasp one shoe in the box.",
                f"The robotic arm descends toward one shoe in the box, preparing to pick it up.",
                f"Lowering smoothly, the robot targets one shoe in the box for pickup.",
                f"The arm begins its descent to approach one shoe in the box.",
                f"With precision, the robot lowers its arm toward one shoe in the box."
            ])
            data.append([
                f"The gripper closes around the shoe, securing it.",
                f"The robot’s gripper clasps the shoe with a firm hold.",
                f"The arm grips the shoe tightly.",
                f"The robot successfully grabs the shoe.",
                f"With a steady grip, the arm secures the shoe."
            ])
            data.append([
                f"The robot arm raises the shoe off the table.",
                f"the shoe is lifted into the air.",
                f"The arm elevates the shoe with care.",
                f"The robot smoothly lifts the shoe.",
                f"the shoe is brought upward by the robot arm."
            ])
            data.append([
                f"The arm moves the shoe aside above the table.",
                f"The robot moves the shoe directly above the table.",
                f"The shoe is positioned precisely above the table.",
                f"The robotic arm shifts the shoe into placing position above the table.",
                f"The arm navigates the shoe to hover over the table."
            ])
            data.append([
                "The robot gently places the shoe onto the table.",
                "With precision, the robotic arm sets the shoe down on the table.",
                "The manipulator slowly lowers the shoe onto the table’s surface.",
                "Carefully, the robot deposits the shoe on the table.",
                "The gripper releases the shoe in a controlled descent onto the table."
            ])
            data.append([
                f"The robot arm moves above another shoe, aiming to grasp the other shoe in the box.",
                f"The robotic arm moves toward another shoe in the box, preparing to pick it up.",
                f"The robot targets the other shoe in the box for pickup.",
                f"The arm begins its movement to approach another shoe in the box.",
                f"With precision, the robot moves its arm toward another shoe in the box."
            ])
            data.append([
                f"The gripper closes around the shoe, securing it.",
                f"The robot’s gripper clasps the shoe with a firm hold.",
                f"The arm grips the shoe tightly.",
                f"The robot successfully grabs the shoe.",
                f"With a steady grip, the arm secures the shoe."
            ])
            data.append([
                f"The robot arm raises the shoe off the table.",
                f"the shoe is lifted into the air.",
                f"The arm elevates the shoe with care.",
                f"The robot smoothly lifts the shoe.",
                f"the shoe is brought upward by the robot arm."
            ])
            data.append([
                f"The arm moves the shoe aside above the table.",
                f"The robot moves the shoe directly above the table.",
                f"The shoe is positioned precisely above the table.",
                f"The robotic arm shifts the shoe into placing position above the table.",
                f"The arm navigates the shoe to hover over the table."
            ])
            data.append([
                "The robot gently places the shoe onto the table.",
                "With precision, the robotic arm sets the shoe down on the table.",
                "The manipulator slowly lowers the shoe onto the table’s surface.",
                "Carefully, the robot deposits the shoe on the table.",
                "The gripper releases the shoe in a controlled descent onto the table."
            ])
    elif task_name == 'tower4':
        if lang_level == 1:
            data.append([
                "The robot arm lowers and positions the gripper above the $colors0 block.",
                "The robotic arm descends to hover over the initial $colors0 block.",
                "The manipulator aligns its gripper with the first $colors0 block's position.",
                "The end effector moves downward to position itself over the starting $colors0 block.",
                "The gripper is centered above the first $colors0 block in the stack sequence."
            ])
            data.append([
                "The gripper grasps the $colors0 block.",
                "The robotic fingers close securely around the $colors0 block.",
                "The end effector clamps firmly onto the $colors0 block.",
                "The gripper acquires a solid grip on the $colors0 block.",
                "The manipulator securely grasps the $colors0 block."
            ])
            data.append([
                "The gripper lifts the $colors0 block.",
                "The arm raises the $colors0 block vertically upward.",
                "The manipulator elevates the $colors0 block from its initial position.",
                "The gripper hoists the $colors0 block into the air.",
                "The $colors0 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves $colors0 block above the target position.",
                "The arm transports the $colors0 block to hover over the stacking location.",
                "The manipulator carries the $colors0 block to the designated stacking area.",
                "The gripper positions the $colors0 block above where it will be placed.",
                "The $colors0 block is moved into position for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the $colors0 block at the target position.",
                "The gripper descends and opens to deposit the $colors0 block.",
                "The arm carefully places the $colors0 block at the target location.",
                "The manipulator sets down the $colors0 block in its designated spot.",
                "The $colors0 block is gently released onto the target position."
            ])
            data.append([
                "The robot arm retracts a little bit.",
                "The gripper withdraws slightly after placement.",
                "The arm pulls back a short distance from the stack.",
                "The manipulator retreats to avoid collision.",
                "The end effector moves away to prepare for next operation."
            ])
            data.append([
                "The robot arm moves the gripper above the $colors1 block.",
                "The manipulator positions itself over the next $colors1 block in sequence.",
                "The arm aligns the gripper with the $colors1 block.",
                "The end effector moves to hover above the subsequent $colors1 block.",
                "The gripper is centered on the $colors1 block for pickup."
            ])
            data.append([
                "The gripper grasps the $colors1 block.",
                "The robotic fingers close securely around the $colors1 block.",
                "The end effector acquires firm hold of the $colors1 block.",
                "The manipulator firmly grips the $colors1 block.",
                "The gripper clamps onto the $colors1 block with secure pressure."
            ])
            data.append([
                "The gripper lifts the $colors1 block.",
                "The arm raises the $colors1 block vertically upward.",
                "The manipulator elevates the $colors1 block from its initial position.",
                "The gripper hoists the $colors1 block into the air.",
                "The $colors1 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves $colors1 block above the $colors0 block at target position.",
                "The arm transports the $colors1 block to hover over the $colors0 block at the stacking location.",
                "The manipulator carries the $colors1 block to the designated stacking area.",
                "The gripper positions the $colors1 block above the $colors0 block at target position.",
                "The $colors1 block is moved into target position for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the $colors1 block to stack.",
                "The gripper carefully places the second $colors1 block on top of the stack.",
                "The arm carefully places the $colors1 block at the target location.",
                "The manipulator sets down the $colors1 block in its designated spot.",
                "The $colors1 block is gently released onto the target position."
            ])
            data.append([
                "The robot arm retracts a little bit.",
                "The gripper withdraws slightly after placement.",
                "The arm pulls back a short distance from the stack.",
                "The manipulator retreats to avoid collision.",
                "The end effector moves away to prepare for next operation."
            ])
            data.append([
                "The robot arm moves the gripper above the $colors2 block.",
                "The manipulator positions itself over the next $colors2 block in sequence.",
                "The arm aligns the gripper with the $colors2 block.",
                "The end effector moves to hover above the subsequent $colors2 block.",
                "The gripper is centered on the $colors2 block for pickup."
            ])
            data.append([
                "The gripper grasps the $colors2 block.",
                "The robotic fingers close securely around the $colors2 block.",
                "The end effector acquires firm hold of the $colors2 block.",
                "The manipulator firmly grips the $colors2 block.",
                "The gripper clamps onto the $colors2 block with secure pressure."
            ])
            data.append([
                "The gripper lifts the $colors2 block.",
                "The arm raises the $colors2 block vertically upward.",
                "The manipulator elevates the $colors2 block from its initial position.",
                "The gripper hoists the $colors2 block into the air.",
                "The $colors2 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves $colors2 block above the $colors1 block at target position.",
                "The arm transports the $colors2 block to hover over the $colors1 block at the stacking location.",
                "The manipulator carries the $colors2 block to the designated stacking area.",
                "The gripper positions the $colors2 block above the $colors1 block at target position.",
                "The $colors2 block is moved into target position for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the $colors2 block to stack.",
                "The gripper carefully places the third $colors2 block on top of the stack.",
                "The arm carefully places the $colors2 block at the target location.",
                "The manipulator sets down the $colors2 block in its designated spot.",
                "The $colors2 block is gently released onto the target position."
            ])
            data.append([
                "The robot arm retracts a little bit.",
                "The gripper withdraws slightly after placement.",
                "The arm pulls back a short distance from the stack.",
                "The manipulator retreats to avoid collision.",
                "The end effector moves away to prepare for next operation."
            ])
            data.append([
                "The robot arm moves the gripper above the $colors3 block.",
                "The manipulator positions itself over the next $colors3 block in sequence.",
                "The arm aligns the gripper with the $colors3 block.",
                "The end effector moves to hover above the subsequent $colors3 block.",
                "The gripper is centered on the $colors3 block for pickup."
            ])
            data.append([
                "The gripper grasps the $colors3 block.",
                "The robotic fingers close securely around the $colors3 block.",
                "The end effector acquires firm hold of the $colors3 block.",
                "The manipulator firmly grips the $colors3 block.",
                "The gripper clamps onto the $colors3 block with secure pressure."
            ])
            data.append([
                "The gripper lifts the $colors3 block.",
                "The arm raises the $colors3 block vertically upward.",
                "The manipulator elevates the $colors3 block from its initial position.",
                "The gripper hoists the $colors3 block into the air.",
                "The $colors3 block is lifted clear of the surface."
            ])
            data.append([
                "The gripper moves $colors3 block above the $colors2 block at target position.",
                "The arm transports the $colors3 block to hover over the $colors2 block at the stacking location.",
                "The manipulator carries the $colors3 block to the designated stacking area.",
                "The gripper positions the $colors3 block above the $colors2 block at target position.",
                "The $colors3 block is moved into target position for stacking."
            ])
            data.append([
                "The robot arm lowers and releases the $colors3 block to stack.",
                "The gripper carefully places the  $colors3 block on top of the stack.",
                "The arm carefully places the $colors3 block at the target location.",
                "The manipulator sets down the $colors3 block in its designated spot.",
                "The $colors3 block is gently released onto the target position."
            ])
    else:
        print(task_name)
        raise ValueError('not implemented')

    return data

if __name__ == '__main__':
    lang_level = 1
    data_name = f'utils/language_plan/level_{lang_level}_step_instructions.jsonl'
    data = {}
    for task_name in ['stack_cups', 'insert_onto_square_peg', 'open_drawer', 'basketball_in_hoop', 'close_box',
                      'empty_dishwasher', 'meat_on_grill', 'place_wine_at_rack_location', 'put_money_in_safe',
                      'reach_and_drag', 'setup_chess_1', 'setup_chess_2', 'setup_chess_3', 'slide_block_to_target',
                      'turn_oven_on', 'close_laptop_lid', 'scoop_with_spatula', 'get_ice_from_fridge',
                      'straighten_rope', 'close_jar', 'meat_off_grill', 'place_cups_1', 'place_cups_2', 'place_cups_3',
                      'push_buttons_1', 'push_buttons_2', 'push_buttons_3', 'put_groceries_in_cupboard',
                      'put_item_in_drawer', 'light_bulb_in', 'slide_block_to_color_target_1',
                      'slide_block_to_color_target_2', 'place_shape_in_shape_sorter', 'stack_blocks_1', 'stack_blocks_2',
                      'stack_blocks_3', 'stack_blocks_4', 'sweep_to_dustpan_of_size_1',
                      'sweep_to_dustpan_of_size_2', 'turn_tap', 'move_hanger', 'hockey', 'wipe_desk',
                      'close_fridge', 'close_microwave', 'open_door', 'open_box', 'pick_and_lift',
                      'pick_up_cup', 'put_cube_in_safe', 'lamp_on', 'pick_and_lift_cylinder',
                      'pick_and_lift_star', 'pick_and_lift_moon', 'pick_and_lift_toy',
                      'open_drawer_long', 'close_fridge2', 'close_laptop_lid2', 'close_microwave2',
                      'open_door2', 'open_box2', 'open_drawer2', 'open_drawer3', 'close_door',
                      'toilet_seat_up', 'open_fridge', 'open_laptop_lid', 'open_microwave', 'close_drawer',
                      'close_grill', 'push_buttons_4', 'take_shoes_out_of_box', 'put_items_in_drawer']:
        instructions = instruction_template(task_name, lang_level)
        if len(instructions) != 0:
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