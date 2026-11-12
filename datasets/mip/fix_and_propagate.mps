NAME          FIXPROP
* Binary chain: X + Y = 1, Y - Z = 0. Minimize X + 2 Y + 3 Z.
ROWS
 N  OBJ
 E  CHOOSE
 E  LINK
COLUMNS
    X         OBJ       1              CHOOSE    1
    Y         OBJ       2              CHOOSE    1
    Y         LINK      1
    Z         OBJ       3              LINK      -1
RHS
    RHS1      CHOOSE    1              LINK      0
BOUNDS
 BV BND1      X
 BV BND1      Y
 BV BND1      Z
ENDATA
