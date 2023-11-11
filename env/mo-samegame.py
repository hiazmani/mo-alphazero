""""
SameGame
Adapted from https://github.com/waldner/samepy/tree/master
"""

import random
import copy


gameinfo = {}
gameinfo['boardcols'] = 15
gameinfo['boardrows'] = 15
BLANK = '.'
gameinfo['ncolors'] = 5
MAXGAMENO = 100000

def getNewBoard(gameid=None):
    # if no gameid is given, generate a random one
    if gameid == None:
        gameid = random.randint(0, MAXGAMENO)

    random.seed(gameid)

    gameinfo['board'] = {}
    gameinfo['score'] = {}

    gameinfo['gameid'] = gameid

    # to support undo/redo
    gameinfo['curmove'] = 0
    gameinfo['maxmove'] = 0

    # actually fill the board
    board = []

    for c in range(gameinfo['boardcols']):
        col = []

        for r in range(gameinfo['boardrows']):
            colorNo = random.randint(0, gameinfo['ncolors'] - 1)
            col.append(colorNo)

        board.append(col)

    gameinfo['board'][gameinfo['curmove']] = board

    calculateAllGroups()

    gameinfo['score'][gameinfo['curmove']] = 0
    gameinfo['mousex'] = 0
    gameinfo['mousey'] = 0
    gameinfo['lastnremoved'] = 0


def gameWon():
    return gameinfo['cellsleft']['total'] == 0


def gameOver():
    return gameinfo['maxgroupsize'] < 2


# return the neighbors of elem which are of its
# same color
def getImmediateNeighbors(cellx, celly):
    board = gameinfo['board'][gameinfo['curmove']]
    colorNo = board[cellx][celly]

    neighbors = []

    # left neighbor
    if cellx > 0 and board[cellx - 1][celly] == colorNo:
        neighbors.append((cellx - 1, celly))

    # right neighbor
    if cellx < gameinfo['boardcols'] - 1 and board[cellx + 1][celly] == colorNo:
        neighbors.append((cellx + 1, celly))

    # upper neighbor
    if celly > 0 and board[cellx][celly - 1] == colorNo:
        neighbors.append((cellx, celly - 1))

    # lower neighbor
    if celly < gameinfo['boardrows'] - 1 and board[cellx][celly + 1] == colorNo:
        neighbors.append((cellx, celly + 1))

    return neighbors


# computes the cell group to which the cell at (cellx, celly) belongs
def calculateGroup(cellx, celly):
    toprocess = set([(cellx, celly)])
    processed = set()

    while len(toprocess) > 0:
        # extract one element
        x, y = tuple(toprocess)[0]

        for n in getImmediateNeighbors(x, y):
            if not n in processed:
                toprocess.add(n)

        toprocess.remove((x, y))
        processed.add((x, y))

    return tuple(sorted(list(processed)))


def calculateAllGroups():
    allgroups = {}
    maxgroupsize = 0

    board = gameinfo['board'][gameinfo['curmove']]

    gameinfo['cellsleft'] = {}
    gameinfo['groupsleft'] = {}

    for colorNo in range(gameinfo['ncolors']):
        gameinfo['cellsleft'][colorNo] = 0
        gameinfo['groupsleft'][colorNo] = {}

    gameinfo['cellsleft']['total'] = 0
    gameinfo['groupsleft']['total'] = {}

    processedcells = {}

    for col in range(gameinfo['boardcols']):
        for row in range(gameinfo['boardrows']):

            colorNo = board[col][row]

            if colorNo != BLANK and not (col, row) in processedcells:

                group = calculateGroup(col, row)
                groupsize = len(group)

                # to avoid processing other cells belonging
                # to the same group
                for cell in group:
                    processedcells[cell] = None

                if not group in gameinfo['groupsleft'][colorNo]:

                    if groupsize > 1: gameinfo['groupsleft'][colorNo][group] = None
                    gameinfo['cellsleft'][colorNo] += groupsize

                    if groupsize > 1: gameinfo['groupsleft']['total'][group] = None
                    gameinfo['cellsleft']['total'] += groupsize

                    if groupsize > maxgroupsize:
                        maxgroupsize = groupsize

    gameinfo['maxgroupsize'] = maxgroupsize


# assuming we already have the list of calculated groups,
# just return the group the given cell belongs to
def getGroup(cellx, celly):
    for group in gameinfo['groupsleft']['total']:
        if (cellx, celly) in group:
            return group
    return ((cellx, celly),)


# implement whatever scoring algorithm here
def getPoints(nremoved):
    return nremoved ** 2


# Remove a group of cells of same color and compute the new board status.
# A copy of current status is made, and the copy is updated and saved.
# The algorithm used to recalculate is not the obvious one. Just because.
def removeGroup(group):
    # if the group is a single cell, do nothing
    if len(group) == 1:
        return

    nremoved = len(group)

    # consider the new move

    score = gameinfo['score'][gameinfo['curmove']]
    newstate = copy.deepcopy(gameinfo['board'][gameinfo['curmove']])
    gameinfo['curmove'] += 1
    gameinfo['board'][gameinfo['curmove']] = newstate
    gameinfo['score'][gameinfo['curmove']] = score
    newstate = gameinfo['board'][gameinfo['curmove']]

    # to handle redo
    gameinfo['maxmove'] = gameinfo['curmove']

    # first, find which columns are affected by the removal.
    # at the same time, blank out the removed cells.
    affectedcols = {}

    for n in group:
        col, row = n
        newstate[col][row] = BLANK
        affectedcols[col] = None

    # second, fill the gaps in the affected columns
    # by moving down things

    for col in affectedcols:

        # create a column of empty cells
        occupiedrows = [BLANK] * gameinfo['boardrows']

        for row in range(0, gameinfo['boardrows']):
            if newstate[col][row] != BLANK:
                occupiedrows.append(newstate[col][row])

        # get last gameinfo['boardrows'] elements, which should
        # correspond to the actually used cells
        newstate[col] = occupiedrows[-gameinfo['boardrows']:]

    # third step: shift columns left if any column is empty
    # same logic as used for filling row gaps, but reversed

    occupiedcols = []
    for col in range(0, gameinfo['boardcols']):
        # if lowest cell is not blank, column is not empty
        if newstate[col][gameinfo['boardrows'] - 1] != BLANK:
            occupiedcols.append(newstate[col])

    occupiedcols.extend([[BLANK] * gameinfo['boardrows'] for x in range(gameinfo['boardcols'])])

    newstate = occupiedcols[:gameinfo['boardcols']]

    # this becomes the current state
    gameinfo['board'][gameinfo['curmove']] = newstate

    # finally, recalculate group info
    calculateAllGroups()

    gameinfo['lastnremoved'] = nremoved
    gameinfo['score'][gameinfo['curmove']] += getPoints(gameinfo['lastnremoved'])


def main():
    gameid = 1
    mo-samegame.init()
    getNewBoard(gameid)
    # main game loop
    while True:

        cellx, celly = phys2LogCoord(gameinfo['mousex'], gameinfo['mousey'])

        curgroup = None

        if context == 'game':

            if cellx != None and cellx < gameinfo['boardcols'] and celly < gameinfo['boardrows'] and \
                    gameinfo['board'][gameinfo['curmove']][cellx][celly] != BLANK:

                # The mouse pointer is currently over a cell.
                if animations or clicked:
                    curgroup = getGroup(cellx, celly)

                if clicked:
                    # user clicked, remove
                    removeGroup(curgroup)
                    clicked = False
                    # update current group after stuff has been removed
                    if animations:
                        curgroup = getGroup(cellx, celly)   # ??? unclear

            if gameWon():
                context = 'endgame'
                showTextScreen("You won!", context)
            elif gameOver():
                context = 'endgame'
                showTextScreen("Game over", context)

        event = waitForEvent(context)



if __name__ == "__main__":
    main()