extends CollisionShape3D

@export var server_path: NodePath

var server: Node

func _ready() -> void:
	server = get_node(server_path)

	body_entered.connect(_on_body_entered)


func _on_body_entered(body: Node3D) -> void:

	if body is RigidBody3D:
		server.eliminate_car(body)
