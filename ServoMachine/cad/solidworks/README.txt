Put SolidWorks Mass Properties reports here (copied as text, same format as
WheelRobot's CAD_UPDATE/*_mass.txt files).

Upper mass
----------
1. In SolidWorks, make a coordinate system at the point where the bows attach
   to the bottom of the upper mass: +X forward, +Y left, +Z up.
2. Mass Properties -> output coordinate system = that CS -> Copy to clipboard.
   Save as cad/solidworks/UpperMass_mass.txt.
3. Export the part as STL in the same CS and save it as
   model/meshes/upper_mass.stl (millimeters).
4. In config/robot.json, under "upper_mass", set:
       "solidworks_report": "UpperMass_mass.txt",
       "mesh": "upper_mass.stl"

The report then replaces mass_lb and the placeholder box inertia; the box size
is still used for the backstop ground-contact box. The parser is the same one
WheelRobot uses (config/solidworks_mass_properties.py, copied unchanged): it
reads the inertia block "Taken at the center of mass and aligned with the
output coordinate system".

Bows
----
The bows flex, so they stay as segment chains built from the strip numbers in
robot.json (width, thickness, modulus, density). A measured strip stiffness
can replace the made-up modulus.
