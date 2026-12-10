import os
import math
import random
import time
from collections import deque
import cv2
import mediapipe as mp

# ---------- Réglages (à ajuster si besoin) ----------
NB_MAINS_MAX = 10      # mains détectées en même temps (6 mains = 30 doigts)
SEUIL_TENDU = 1.6      # au-dessus : le doigt est tendu
SEUIL_POING = 1.2      # en dessous (moyenne des 4 doigts) : poing serré = pierre
COUCOU_AMPLITUDE = 200 # pixels : distance minimale parcourue par le poignet pour un coucou
COUCOU_PAS = 5         # pixels par image : en dessous, le mouvement est ignoré
COUCOU_IMAGES = 30     # nombre d'images observées pour le coucou (environ 1 seconde)
DUREE_JOUEURS = 3      # secondes pour montrer le nombre de joueurs
DUREE_CHOIX = 3        # secondes pour montrer le nombre de rounds
ROUNDS_DEFAUT = 3      # utilisé si aucun doigt n'est levé à la fin du choix

VERT = (0, 255, 0)
ROUGE = (0, 0, 255)
BLANC = (255, 255, 255)
JAUNE = (0, 255, 255)

# Chemin du modèle : on le cherche dans le même dossier que ce fichier,
# peu importe l'endroit d'où on lance le programme
try:
    DOSSIER = os.path.dirname(os.path.abspath(__file__))
except NameError:                            # dans un notebook, __file__ n'existe pas
    DOSSIER = os.getcwd()
MODELE = os.path.join(DOSSIER, "hand_landmarker.task")

# --- Initialisation du détecteur de main ---
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODELE),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=NB_MAINS_MAX,
    min_hand_detection_confidence=0.7
)
landmarker = HandLandmarker.create_from_options(options)

# Liaisons entre les 21 points (squelette de la main)
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

# REGLES DU JEU (pierre-feuille-ciseaux-lézard-Spock) :
# chaque figure bat les deux figures de sa liste.
#   Pierre  bat Ciseaux et Lézard
#   Feuille bat Pierre et Spock
#   Ciseaux battent Feuille et Lézard
#   Lézard  bat Spock et Feuille
#   Spock   bat Ciseaux et Pierre
REGLES = {
    "PIERRE":  ["CISEAUX", "LEZARD"],
    "FEUILLE": ["PIERRE", "SPOCK"],
    "CISEAUX": ["FEUILLE", "LEZARD"],
    "LEZARD":  ["SPOCK", "FEUILLE"],
    "SPOCK":   ["CISEAUX", "PIERRE"],
}

# Où écrire le geste de chaque joueur en bas de l'écran (g = gauche, d = droite, c = centre)
# J1 à gauche, J2 à droite, J3 au milieu
POSITIONS = {1: ["g"], 2: ["g", "d"], 3: ["g", "d", "c"]}

# ---------- Fonctions ----------
def distance(p1, p2):
    # Distance en pixels entre deux points (x, y).
    # Sert à comparer les positions des points de la main (doigts, poignet).
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def count_fingers(points):
    # Compte les doigts levés d'UNE main.
    # Entrée : la liste des 21 points de la main (en pixels).
    # Sortie : un nombre de 0 à 5.
    # Attention : les 4 doigts sont comparés en hauteur, donc la main doit être à peu près droite.
    count = 0
    # Pouce : levé si son bout (4) est plus loin de la base du petit doigt (17) que son articulation (3)
    if distance(points[4], points[17]) > distance(points[3], points[17]):
        count += 1
    # Index, majeur, annulaire, auriculaire : levé si le bout est plus HAUT (y plus petit)
    # que l'articulation du milieu. (bout, articulation) : (8,6) (12,10) (16,14) (20,18)
    for tip, pip in [(8,6), (12,10), (16,14), (20,18)]:
        if points[tip][1] < points[pip][1]:
            count += 1
    return count

def ratios_doigts(points):
    # Calcule un rapport par doigt (index, majeur, annulaire, auriculaire) :
    # distance (bout du doigt - poignet) / distance (base du doigt - poignet)
    # ~2 = doigt tendu, ~1 = doigt replié.
    # Comme on ne compare que des distances, ça marche quelle que soit l'orientation de la main.
    ratios = []
    for tip, base in [(8,5), (12,9), (16,13), (20,17)]:
        ratios.append(distance(points[tip], points[0]) / distance(points[base], points[0]))
    return ratios

def est_poing(points):
    # Renvoie True si aucun des 4 doigts n'est tendu (poing fermé).
    # (Plus utilisée pour le moment : le départ du jeu se fait avec le coucou.)
    return not any(x > SEUIL_TENDU for x in ratios_doigts(points))

def est_coucou(historique):
    # Détecte un coucou (niveau 3 : mouvement de la main).
    # Entrée : l'historique des positions x du poignet sur les dernières images.
    # Sortie : True si le poignet a parcouru une grande distance et changé de sens au moins 2 fois.
    if len(historique) < historique.maxlen:          # pas encore assez d'images observées
        return False
    xs = list(historique)
    if max(xs) - min(xs) < COUCOU_AMPLITUDE:         # pas assez de déplacement
        return False
    changements = 0
    sens = 0                                         # 1 = vers la droite, -1 = vers la gauche
    for a, b in zip(xs, xs[1:]):
        dx = b - a
        if abs(dx) >= COUCOU_PAS:                    # on ignore les petits mouvements
            nouveau = 1 if dx > 0 else -1
            if sens != 0 and nouveau != sens:
                changements += 1                     # la main a changé de direction
            sens = nouveau
    return changements >= 2

def reconnaitre_geste(points):
    # Reconnaît le geste d'UNE main (niveau 2 : position des doigts).
    # Sortie : "PIERRE", "FEUILLE", "CISEAUX", "LEZARD", "SPOCK" ou "?" (geste inconnu).
    r = ratios_doigts(points)
    tendus = [x > SEUIL_TENDU for x in r]            # [index, majeur, annulaire, auriculaire]

    if all(tendus):
        # 4 doigts tendus : FEUILLE, ou SPOCK s'il y a un grand écart entre majeur (12) et annulaire (16)
        ecart_milieu = distance(points[12], points[16])
        ecart_cotes = max(distance(points[8], points[12]), distance(points[16], points[20]))
        if ecart_milieu > 1.5 * ecart_cotes:
            return "SPOCK"
        return "FEUILLE"
    if tendus == [True, True, False, False]:
        return "CISEAUX"                             # index + majeur seulement
    if not any(tendus):
        # Aucun doigt tendu : PIERRE si le poing est bien serré, LEZARD si les doigts sont à moitié repliés (bec)
        if sum(r) / 4 < SEUIL_POING:
            return "PIERRE"
        return "LEZARD"
    return "?"

def assigner(mains, n):
    # Attribue les mains aux joueurs d'après leur position horizontale (poignet).
    # Entrée : la liste des mains détectées, et le nombre de joueurs n.
    # Sortie : une liste de n mains dans l'ordre J1, J2, J3 (None si un joueur n'a pas de main).
    # J1 = main la plus à gauche, J2 = la plus à droite, J3 = celle du milieu.
    triees = sorted(mains, key=lambda m: m[0][0])[:n]
    if n == 3 and len(triees) == 3:
        triees = [triees[0], triees[2], triees[1]]
    return triees + [None] * (n - len(triees))

def resoudre(gestes):
    # Compare chaque geste avec tous les autres, selon les REGLES du jeu.
    # Entrée : la liste des gestes joués (un par participant).
    # Sortie : gains[k] = nombre d'adversaires battus par k, pertes[k] = nombre de défaites de k.
    # Un geste "?" est ignoré : il ne gagne et ne perd contre personne.
    n = len(gestes)
    gains = [0] * n
    pertes = [0] * n
    for i in range(n):
        for j in range(n):
            if i != j and gestes[i] != "?" and gestes[j] != "?":
                if gestes[j] in REGLES[gestes[i]]:
                    gains[i] += 1                    # i bat j
                elif gestes[i] in REGLES[gestes[j]]:
                    pertes[i] += 1                   # j bat i
    return gains, pertes

def dessiner_main(frame, points, couleur_lignes, couleur_points):
    # Dessine le squelette d'une main : des lignes entre les points, et un rond sur chaque point.
    for a, b in CONNECTIONS:
        cv2.line(frame, points[a], points[b], couleur_lignes, 2)
    for p in points:
        cv2.circle(frame, p, 5, couleur_points, -1)

def texte_centre(frame, texte, y, echelle, couleur, epaisseur):
    # Écrit un texte centré horizontalement, à la hauteur y.
    (tw, th), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, echelle, epaisseur)
    x = (frame.shape[1] - tw) // 2
    cv2.putText(frame, texte, (x, y), cv2.FONT_HERSHEY_SIMPLEX, echelle, couleur, epaisseur)

def texte_bas(frame, texte, pos):
    # Écrit un texte en bas de l'écran : à gauche (g), à droite (d) ou au centre (c).
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    if pos == "g":
        x = 10
    elif pos == "d":
        x = w - tw - 10
    else:
        x = (w - tw) // 2
    cv2.putText(frame, texte, (x, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLANC, 2)

# ---------- Caméra ----------
cam = cv2.VideoCapture(1)                    # 0 pour la webcam intégrée
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)                         # image HD
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))   # format qui permet plus d'images/s en HD
cam.set(cv2.CAP_PROP_AUTOFOCUS, 1)

timestamp = 0

# ---------- Variables du jeu ----------
etat = "attente"        # attente -> joueurs -> choix -> compte -> resultat -> (compte ...) -> final -> attente
nb_joueurs = 1          # 1 = contre l'IA, 2 ou 3 = joueurs entre eux
noms = ["Toi", "IA"]    # noms des participants (qui ont un score)
scores = [0, 0]
nb_rounds = ROUNDS_DEFAUT
manche = 0              # numéro du round en cours
t_etat = 0              # moment où l'état actuel a commencé
historique = deque(maxlen=COUCOU_IMAGES)   # positions x du poignet (pour détecter le coucou)
gestes = []             # gestes joués au dernier round (un par participant)
texte_issue = ""        # texte du résultat du round
couleur_issue = BLANC
couleurs_mains = []     # couleur de chaque main de joueur après le round (None = normale)

while True:
    ret, frame = cam.read()
    frame = cv2.flip(frame, 1)               # effet miroir
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    timestamp += 33
    result = landmarker.detect_for_video(mp_image, timestamp)

    # Liste des mains : chaque main = liste de 21 points en pixels
    mains = [[(int(p.x * w), int(p.y * h)) for p in hand] for hand in result.hand_landmarks]

    # Total des doigts levés sur toutes les mains (pas de limite : 6 mains = 30 doigts)
    total = sum(count_fingers(m) for m in mains)

    # Mains des joueurs (dans l'ordre J1, J2, J3)
    joueurs = assigner(mains, nb_joueurs)

    # Couleur des mains pendant le résultat (vert = gagne, rouge = perd)
    couleur_main = {}
    if etat == "resultat":
        for j, m in enumerate(joueurs):
            if m is not None and couleurs_mains[j] is not None:
                couleur_main[id(m)] = couleurs_mains[j]

    for points in mains:
        c = couleur_main.get(id(points))
        if c is not None:
            dessiner_main(frame, points, c, c)       # main colorée (vert ou rouge)
        else:
            dessiner_main(frame, points, BLANC, ROUGE)   # main normale

    now = time.time()

    # ---------- Logique du jeu ----------
    if etat == "attente":
        # Départ du jeu : faire un coucou avec la main ouverte (au moins 4 doigts levés).
        # On suit la main la plus à gauche de l'écran (joueurs[0]).
        main = joueurs[0]
        if main is not None:
            historique.append(main[0][0])            # position x du poignet
            if count_fingers(main) >= 4 and est_coucou(historique):
                etat = "joueurs"                     # coucou détecté : on passe au choix des joueurs
                t_etat = now
                historique.clear()
        else:
            historique.clear()                       # pas de main : on repart de zéro
        texte_centre(frame, "Fais coucou pour jouer", h - 20, 0.9, BLANC, 2)

    elif etat == "joueurs":
        # REGLE : pendant 3 secondes, le nombre de doigts levés donne le nombre de joueurs (1 à 3).
        # 0 ou 1 doigt = partie contre l'IA, 2 doigts = 2 joueurs, 3 doigts = 3 joueurs.
        reste = DUREE_JOUEURS - (now - t_etat)
        if reste > 0:
            texte_centre(frame, "Combien de joueurs ? (1 a 3)", 100, 1.2, BLANC, 3)
            texte_centre(frame, str(max(1, min(total, 3))), h // 2 + 55, 5, JAUNE, 10)
            texte_centre(frame, "0 ou 1 = contre l'IA", h - 50, 0.8, BLANC, 2)
            texte_centre(frame, f"{int(reste) + 1}", h - 15, 1, BLANC, 2)
        else:
            nb_joueurs = max(1, min(total, 3))       # valeur à la fin des 3 secondes
            if nb_joueurs == 1:
                noms = ["Toi", "IA"]                 # contre l'IA : l'IA est un participant
            else:
                noms = ["J1", "J2", "J3"][:nb_joueurs]
            etat = "choix"
            t_etat = now

    elif etat == "choix":
        # REGLE : pendant 3 secondes, le nombre de doigts levés donne le nombre de rounds (1 à 10).
        # Si aucun doigt n'est levé à la fin, on joue ROUNDS_DEFAUT rounds (3).
        reste = DUREE_CHOIX - (now - t_etat)
        if reste > 0:
            texte_centre(frame, "Combien de rounds ? (1 a 10)", 100, 1.2, BLANC, 3)
            texte_centre(frame, str(min(total, 10)), h // 2 + 55, 5, JAUNE, 10)
            texte_centre(frame, f"{int(reste) + 1}", h - 20, 1, BLANC, 2)
        else:
            nb_rounds = min(total, 10) if total > 0 else ROUNDS_DEFAUT
            manche = 1
            scores = [0] * len(noms)                 # tous les scores repartent à 0
            etat = "compte"
            t_etat = now

    elif etat == "compte":
        # REGLE : décompte de 5 à 0 (une seconde chacun). Le geste est lu à la fin du 0.
        ecoule = now - t_etat
        if ecoule < 6:
            texte_centre(frame, str(5 - int(ecoule)), h // 2 + 55, 5, JAUNE, 10)
            # Geste de chaque joueur vu en direct (utile pour régler)
            for j in range(nb_joueurs):
                g = reconnaitre_geste(joueurs[j]) if joueurs[j] is not None else "?"
                texte_bas(frame, f"{noms[j]} : {g}", POSITIONS[nb_joueurs][j])
        else:
            # Fin du 0 : on lit le geste de chaque joueur
            gestes = [reconnaitre_geste(m) if m is not None else "?" for m in joueurs]

            # REGLE : contre l'IA, elle choisit au hasard une des 5 figures
            if nb_joueurs == 1:
                gestes.append(random.choice(list(REGLES)))

            # REGLE : chaque participant marque 1 point par adversaire battu
            gains, pertes = resoudre(gestes)
            for k in range(len(gestes)):
                scores[k] += gains[k]

            # Texte du résultat du round
            if nb_joueurs == 1:
                if gestes[0] == "?":
                    texte_issue, couleur_issue = "Geste non reconnu", JAUNE   # round nul
                elif gains[0] > 0:
                    texte_issue, couleur_issue = "GAGNE", VERT                # je bats l'IA
                elif gains[1] > 0:
                    texte_issue, couleur_issue = "PERDU", ROUGE               # l'IA me bat
                else:
                    texte_issue, couleur_issue = "NUL", BLANC                 # même geste = égalité
            else:
                # REGLE : à plusieurs, le meilleur du round est celui qui bat le plus d'adversaires
                meilleur = max(gains)
                gagnants = [noms[k] for k in range(len(gains)) if gains[k] == meilleur]
                if meilleur == 0:
                    texte_issue = "NUL"                                       # personne n'a battu personne
                elif len(gagnants) == 1:
                    texte_issue = gagnants[0] + " GAGNE"
                else:
                    texte_issue = "EGALITE"                                   # plusieurs meilleurs
                couleur_issue = BLANC

            # REGLE : la main devient verte si le joueur bat plus d'adversaires qu'il n'en perd,
            # rouge si c'est l'inverse, et reste normale si c'est égal
            couleurs_mains = []
            for j in range(nb_joueurs):
                if gains[j] > pertes[j]:
                    couleurs_mains.append(VERT)
                elif gains[j] < pertes[j]:
                    couleurs_mains.append(ROUGE)
                else:
                    couleurs_mains.append(None)

            etat = "resultat"
            t_etat = now

    elif etat == "resultat":
        # Contre l'IA : son choix s'affiche à droite de l'écran
        if nb_joueurs == 1:
            cv2.putText(frame, "IA :", (w - 250, h // 2 - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, BLANC, 2)
            cv2.putText(frame, gestes[1], (w - 250, h // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 1, JAUNE, 2)
        # Geste de chaque joueur en bas
        for j in range(nb_joueurs):
            texte_bas(frame, f"{noms[j]} : {gestes[j]}", POSITIONS[nb_joueurs][j])
        texte_centre(frame, texte_issue, h // 2, 2, couleur_issue, 5)
        if now - t_etat > 3:                         # 3 secondes d'affichage
            manche += 1
            # REGLE : la partie s'arrête quand tous les rounds ont été joués
            etat = "final" if manche > nb_rounds else "compte"
            t_etat = now

    elif etat == "final":
        # REGLE : le gagnant de la partie est celui qui a le plus de points. Même score = égalité.
        if nb_joueurs == 1:
            if scores[0] > scores[1]:
                fin, couleur_fin = "VICTOIRE !", VERT
            elif scores[0] < scores[1]:
                fin, couleur_fin = "DEFAITE", ROUGE
            else:
                fin, couleur_fin = "EGALITE", BLANC
        else:
            meilleur = max(scores)
            gagnants = [noms[k] for k in range(len(scores)) if scores[k] == meilleur]
            if len(gagnants) == 1:
                fin, couleur_fin = gagnants[0] + " GAGNE !", VERT
            else:
                fin, couleur_fin = "EGALITE", BLANC
        texte_centre(frame, fin, h // 2, 2, couleur_fin, 5)
        if nb_joueurs == 1:
            ligne = f"Toi {scores[0]} - {scores[1]} IA"
        else:
            ligne = " - ".join(f"{noms[k]} {scores[k]}" for k in range(len(noms)))
        texte_centre(frame, ligne, h // 2 + 60, 1.2, BLANC, 3)
        if now - t_etat > 5:
            etat = "attente"
            nb_joueurs = 1                           # on repart de zéro pour la prochaine partie

    # ---------- Affichage ----------
    # Compteur de doigts en haut à gauche
    cv2.putText(frame, f"Doigts : {total}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, VERT, 3)

    # Round et score en haut au centre
    if etat in ("compte", "resultat"):
        texte_centre(frame, f"Round {min(manche, nb_rounds)}/{nb_rounds}", 40, 1.2, BLANC, 3)
        if nb_joueurs == 1:
            ligne = f"Toi {scores[0]} - {scores[1]} IA"
        else:
            ligne = " - ".join(f"{noms[k]} {scores[k]}" for k in range(len(noms)))
        texte_centre(frame, ligne, 75, 0.9, BLANC, 2)

    # Geste de la main en bas à gauche, en dehors des tours de jeu
    # (pendant les tours, les gestes sont déjà écrits en bas par le jeu)
    if etat not in ("compte", "resultat") and joueurs[0] is not None:
        texte_bas(frame, "Geste : " + reconnaitre_geste(joueurs[0]), "g")

    cv2.imshow("Camera", frame)
    if cv2.waitKey(1) == 27:                 # Echap pour quitter
        break

cam.release()
cv2.destroyAllWindows()
for _ in range(10):
    cv2.waitKey(50)